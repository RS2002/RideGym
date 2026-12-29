"""Train the local dispatcher or fine-tune a Triple-BERT policy."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from benchmark.config import BenchmarkConfig, load_split_window_paths, make_benchmark_env
from benchmark.runner import run_episode
from benchmark.training import evaluation_config

from .assignment import AssignmentInputs, AssignmentTripleBERT
from .dispatch import Dispatcher, architecture, dispatch_actions, encoder_for
from .learner import LATENT_STD, Learner, TrainConfig
from .matching import gaussian_policy_scores, pretrain_scores, solve_matching
from .model import ModelConfig, TripleBERT
from .replay import Transition


@torch.no_grad()
def sample_action(learner, state, rng, step, finetune):
    inputs = state.tensors(learner.device)
    model, cfg = learner.model, learner.cfg
    if finetune:
        out = model.context(inputs)
        noise = rng.normal(0.0, LATENT_STD, out.mean.shape).astype(np.float32)
        z = out.mean + torch.as_tensor(noise, device=learner.device)
        logits = model.scores(out, z)
        scores = gaussian_policy_scores(
            logits.cpu().numpy(), state.legal, 1.0, cfg.exploration_std, rng
        )
    else:
        scores = model.local_q(inputs).cpu().numpy()
        scores = pretrain_scores(scores, state.legal, cfg, step, rng)
    return solve_matching(scores, state.legal)


def episode(env, encoder, learner, rng, seed, step, epoch, finetune):
    learner.model.train(not finetune)
    observations, _ = env.reset(seed=seed)
    encoder.reset()
    state = encoder.encode(observations, env, finetune=finetune)
    trajectory, losses, rewards = [], [], []
    while True:
        action = sample_action(learner, state, rng, step, finetune)
        observations, raw, dones, _ = env.step(dispatch_actions(state, action))
        done = bool(dones["__all__"])
        successor = encoder.encode(observations, env, finetune=finetune)
        values = np.array([raw[d] for d in state.driver_ids], dtype=np.float32)
        row = Transition(state, action, values, successor, done)
        step += 1
        rewards.append(math.fsum(raw.values()))
        if finetune:
            trajectory.append(row)
        else:
            loss = learner.pretrain_step(row)
            if loss is not None:
                losses.append(loss)
        state = successor
        if done:
            break
    reward = math.fsum(rewards)
    if finetune:
        metrics = learner.finetune_episode(trajectory, epoch, reward)
    else:
        metrics = {"pretrain_loss": mean(losses) if losses else None}
    return {
        "epoch": epoch,
        "seed": seed,
        "global_step": step,
        "total_reward": reward,
        "pretrain_updates": learner.pretrain_updates,
        "critic_updates": learner.critic_updates,
        "actor_updates": learner.actor_updates,
        **metrics,
    }


def evaluate(model, features, bm, finetune, epoch, split, hours, seed, run_dir):
    hours = hours if bm.network_kind == "nyc" else [None]
    rewards = []
    for hour in hours:
        cfg = evaluation_config(replace(bm, seed=seed), split, hour)
        dispatch = Dispatcher(cfg, model, finetune, features)
        label = f"{split}_ep{epoch}_{hour}" if hour is not None else f"{split}_ep{epoch}"
        summary, _ = run_episode(dispatch, label, cfg, str(run_dir / "eval_details"), verbose=False)
        rewards.append(summary["total_reward"])
        log(
            run_dir / "eval_log.csv",
            {
                "epoch": epoch,
                "split": split,
                "hour": hour,
                "seed": cfg.seed,
                "total_reward": rewards[-1],
                "service_rate": summary["service_rate"],
            },
        )
    score = mean(rewards)
    print(f"[{split}] epoch {epoch} mean reward {score:.2f}", flush=True)
    return score


def log(path, row):
    new = not path.exists()
    with path.open("a", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def save(path, learner, features, stage, epoch):
    model = learner.model
    blob = {
        "stage": stage,
        "epoch": epoch,
        "model_config": asdict(model.cfg),
        "feature_config": features,
        "model": model.state_dict(),
        "mean_rate": model.mean_rate,
        "training": asdict(learner.cfg),
    }
    if isinstance(model, AssignmentTripleBERT):
        blob["variant"] = "assignment_interpolated_half"
    temporary = path.with_suffix(".tmp")
    torch.save(blob, temporary)
    temporary.replace(path)


def train(args):
    data = json.loads(args.config.read_text())
    bm = BenchmarkConfig(**data["benchmark"])
    cfg = TrainConfig(**data["training"])
    finetune = args.stage == "finetune"
    settings = data["run"]
    assignment_path = getattr(args, "assignment_checkpoint", None)
    if assignment_path:
        if not finetune:
            raise ValueError("--assignment-checkpoint is only valid with --stage finetune")
        settings = {**settings, **data.get("assignment_run", {})}
    epochs = settings[args.stage + "_epochs"] if args.epochs is None else args.epochs
    seed = settings[args.stage + "_seed"] if args.seed is None else args.seed
    if min(epochs, settings["eval_every"], settings["threads"]) < 1 or seed < 0:
        raise ValueError(
            "Epochs, evaluation interval and threads must be positive. Seed must be nonnegative."
        )
    if not bm.allow_idle or bm.nyc_split != "train":
        raise ValueError("Use allow_idle=true and nyc_split=train")
    if finetune != bool(args.checkpoint):
        raise ValueError("Provide --checkpoint only for finetune, using a pretrain checkpoint")
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        raise ValueError("Choose an empty run directory")
    torch.set_num_threads(settings["threads"])
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model_cfg = ModelConfig(**data["model"])
    features = None
    if finetune:
        source = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        if source["stage"] != "pretrain":
            raise ValueError("Fine-tuning starts from a pretrain checkpoint")
        model_cfg = architecture(source)
        features = source["feature_config"]
    if assignment_path:
        model_cfg = replace(model_cfg, qk_dim=model_cfg.hidden)
        assignment = torch.load(assignment_path, weights_only=True, map_location="cpu")
        model = AssignmentTripleBERT(
            model_cfg, assignment=assignment, gamma=cfg.gamma, reward_scale=cfg.global_reward_scale
        )
        model.transfer_map(source["model"])
        features = dict(features, driver_sequence=AssignmentInputs.sequence_schema)
    else:
        model = TripleBERT(
            model_cfg, finetune=finetune, gamma=cfg.gamma, reward_scale=cfg.global_reward_scale
        )
        if finetune:
            model.transfer_pretrained(source["model"])
    if finetune:
        torch.manual_seed(seed + 50000)
    learner = Learner(model.to(args.device), cfg, seed, finetune)
    windows = []
    if bm.network_kind == "nyc":
        if not bm.nyc_splits_dir:
            raise ValueError("Specify nyc_splits_dir for held-out evaluation")
        if finetune and settings["finetune_windows"]:
            paths = load_split_window_paths(bm.nyc_splits_dir, "train")
            indices = settings["finetune_windows"]
            if any(i < 0 or i >= len(paths) for i in indices):
                raise ValueError(
                    "Check finetune_windows against the train manifest or use [] for all"
                )
            windows = [paths[i] for i in indices for _ in range(2)]
        if not settings["eval_hours"]:
            raise ValueError("Specify at least one evaluation hour")
        for hour in settings["eval_hours"]:
            evaluation_config(bm, "val", hour)
    checkpoints = args.run_dir / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    settings[args.stage + "_seed"] = seed
    settings[args.stage + "_epochs"] = epochs
    resolved = {
        "benchmark": asdict(bm),
        "model": asdict(model_cfg),
        "training": asdict(cfg),
        "run": settings,
        "stage": args.stage,
        "device": args.device,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "assignment_checkpoint": str(assignment_path) if assignment_path else None,
    }
    (args.run_dir / "config.json").write_text(json.dumps(resolved, indent=2) + "\n")
    env = None
    previous = None
    step = 0
    best = -math.inf
    for epoch in range(1, epochs + 1):
        env_seed = (seed * 100 if finetune else seed) + epoch - 1
        current = windows[(epoch - 1) % len(windows)] if windows else None
        if env is None or current != previous:
            if env is not None and hasattr(env, "close"):
                env.close()
            config = replace(bm, nyc_splits_dir=None, nyc_order_path=current) if current else bm
            env = make_benchmark_env(config)
            previous = current
            encoder = encoder_for(config, env, model, features)
            features = encoder.to_dict()
        if finetune:
            rng = np.random.default_rng(env_seed)
        row = episode(env, encoder, learner, rng, env_seed, step, epoch, finetune)
        step = row["global_step"]
        if finetune:
            for metric in ("actor_grad", "changed", "pair_abs_q", "agreement", "state_norm"):
                row.setdefault(metric, None)
        row["train_window"] = Path(current).name if current else ""
        log(args.run_dir / "train_log.csv", row)
        print(f"[{args.stage}] epoch {epoch} reward {row['total_reward']:.2f}", flush=True)
        if epoch % settings["eval_every"] == 0 or epoch == epochs:
            score = evaluate(
                model,
                features,
                bm,
                finetune,
                epoch,
                "val",
                settings["eval_hours"],
                settings["eval_seed"],
                args.run_dir,
            )
            if score > best:
                best = score
                save(checkpoints / "triple_bert_best.pt", learner, features, args.stage, epoch)
            save(checkpoints / "triple_bert_final.pt", learner, features, args.stage, epoch)
    if hasattr(env, "close"):
        env.close()
    if args.test:
        evaluate(
            model,
            features,
            bm,
            finetune,
            epochs,
            "test",
            settings["eval_hours"],
            settings["eval_seed"],
            args.run_dir,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--stage", choices=["pretrain", "finetune"], required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--assignment-checkpoint",
        type=Path,
        help="Initialize local utilities from Assignment-Net and the map from --checkpoint",
    )
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--test", action="store_true", help="Evaluate the frozen final weights on test"
    )
    train(parser.parse_args())


if __name__ == "__main__":
    main()
