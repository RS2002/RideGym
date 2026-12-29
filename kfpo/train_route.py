"""Route-aware OSPO and KFPO with one complete episode per round."""

import json
import math
from dataclasses import asdict, dataclass, replace
from typing import Optional, Tuple

import numpy as np
import torch

from benchmark.config import load_split_window_paths
from benchmark.runner import run_episode
from benchmark.training import evaluation_config
from kfpo.dispatch import ROUTE_TEMPERATURES, route_dispatch, route_model
from kfpo.kfpo_agent import KFPOAgent, KFPOConfig
from kfpo.kfpo_buffer import sample_k
from kfpo.route import RoutePolicy, ScaleRoute, collect, update
from kfpo.train_kfpo import _write_csv


@dataclass
class RouteSettings:
    decoder: str = "logit"
    k_strategy: str = "random"
    seed: int = 0
    rounds: int = 6
    train_windows: Tuple[int, ...] = (1, 22, 28, 61, 58, 76)
    eval_hours: Tuple[int, ...] = (8, 12, 18)
    eval_every: int = 6
    stage1_lr: float = 0.005
    stage2_lr: Optional[float] = None
    deploy_temperature: Optional[float] = None


def prepare(settings, bm, args):
    if not bm.allow_idle or bm.nyc_split != "train":
        raise ValueError("Route training requires private idle actions and the training split")
    if bm.network_kind == "nyc":
        if not bm.nyc_splits_dir or not settings.train_windows or min(settings.train_windows) < 0:
            raise ValueError("Specify a NYC split directory and non-negative train_windows")
        if not settings.eval_hours or any(h not in range(24) for h in settings.eval_hours):
            raise ValueError("Specify evaluation hours in [0, 23]")
    for key in ("decoder", "k_strategy", "seed", "rounds"):
        value = getattr(args, key)
        if value is not None:
            setattr(settings, key, value)
    if settings.rounds <= 0 or settings.eval_every <= 0:
        raise ValueError("rounds and eval_every must be positive")
    if settings.decoder not in ROUTE_TEMPERATURES:
        raise ValueError("Unknown route decoder")
    if settings.deploy_temperature is None:
        settings.deploy_temperature = ROUTE_TEMPERATURES[settings.decoder]
    if settings.deploy_temperature <= 0:
        raise ValueError("deploy_temperature must be positive")
    if settings.stage2_lr is None:
        settings.stage2_lr = 0.005 if settings.decoder == "probability" else 0.0005
    parent = None
    if args.checkpoint is not None:
        if settings.decoder == "logit":
            raise ValueError("A positive fleet scale leaves logit matching invariant")
        parent = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        if "weights" not in parent or "mode" not in parent:
            raise ValueError("Fine-tuning requires a route scorer checkpoint")
        model, decoder, temperature = route_model(parent)
        if isinstance(model, ScaleRoute) or parent["epoch"] < 1:
            raise ValueError("Expected a trained stage-1 scorer")
        strategy = parent.get("k_strategy", parent.get("cfg", {}).get("k_strategy"))
        if (decoder, temperature, parent["seed"], strategy) != (
            settings.decoder,
            settings.deploy_temperature,
            settings.seed,
            settings.k_strategy,
        ):
            raise ValueError("Use the scorer's decoder, deployment temperature, seed and K strategy")

    cfg = KFPOConfig(
        seed=settings.seed,
        k_strategy=settings.k_strategy,
        stage1_lr=settings.stage1_lr,
        stage2_lr=settings.stage2_lr,
        kl_reference="behaviour",
        anti_harm_coef=0.0,
    )
    return cfg, parent


@torch.inference_mode()
def evaluate(settings, bm, model, split, epoch, rows, run_dir):
    hours = settings.eval_hours if bm.network_kind == "nyc" else [None]
    for hour in hours:
        scenario = evaluation_config(bm, split, hour)
        dispatcher = route_dispatch(
            scenario, model, settings.decoder, settings.deploy_temperature, settings.seed
        )
        summary, _ = run_episode(dispatcher, "kfpo_route", scenario, verbose=False)
        rows.append(
            {
                "epoch": epoch,
                "split": split,
                "hour": hour,
                "seed": scenario.seed,
                "action_seed": dispatcher.action_seed,
                "total_reward": summary["total_reward"],
                "service_rate": summary["service_rate"],
                "complete_rate": summary["complete_rate"],
                "avg_wait_time": summary["avg_wait_time"],
                "avg_detour_time": summary["avg_detour_time"],
                "collisions": dispatcher.counts["collisions"],
            }
        )
        print(f"[{split}] epoch={epoch} hour={hour} reward={summary['total_reward']:.2f}", flush=True)
    _write_csv(run_dir / "eval_log.csv", rows)


def train(settings, bm, cfg, parent, run_dir, test):
    torch.set_num_threads(1)
    torch.manual_seed(settings.seed)
    model = RoutePolicy()
    tune = parent is not None
    if tune:
        model.load_state_dict(parent["weights"])
    agent = KFPOAgent(10, 7, cfg, model)
    if tune:
        agent.build_stage2(ScaleRoute())
    offset = parent["epoch"] if tune else 0
    temperature = settings.deploy_temperature if tune else 1.0
    k_rng = np.random.default_rng(settings.seed + 474)
    if bm.network_kind == "nyc":
        paths = load_split_window_paths(bm.nyc_splits_dir, "train")
        if max(settings.train_windows) >= len(paths):
            raise ValueError("train_windows contains an index beyond the training split")
        for hour in settings.eval_hours:
            evaluation_config(bm, "val", hour)

    checkpoints = run_dir / "checkpoints"
    checkpoints.mkdir(parents=True)
    config = {"route": asdict(settings), "benchmark": asdict(bm)}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    training, evaluations = [], []
    for epoch in range(1, settings.rounds + 1):
        window = None
        scenario = bm
        if bm.network_kind == "nyc":
            window = settings.train_windows[(epoch - 1) % len(settings.train_windows)]
            scenario = replace(bm, nyc_splits_dir=None, nyc_order_path=paths[window])
        env_seed = settings.seed * 100 + offset + epoch - 1
        steps, reward, counts = collect(
            scenario, agent.model, settings.decoder, temperature, env_seed
        )
        k = sample_k(settings.k_strategy, len(steps) - 1, k_rng)
        stats = update(agent, steps, k, temperature, tune)
        del steps
        if not math.isfinite(stats["loss"]):
            raise ValueError("Non-finite route objective")
        training.append(
            {
                "epoch": epoch,
                "window": window,
                "env_seed": env_seed,
                "k": k,
                "updates": epoch * cfg.train_iters,
                "total_reward": reward,
                **counts,
                **stats,
            }
        )
        _write_csv(run_dir / "train_log.csv", training)
        print(f"[train] epoch={epoch} K={k} reward={reward:.2f}", flush=True)
        if epoch % settings.eval_every == 0 or epoch == settings.rounds:
            evaluate(settings, bm, agent.model, "val", epoch, evaluations, run_dir)
            blob = {
                "mode": settings.decoder,
                "deploy_temperature": settings.deploy_temperature,
                "seed": settings.seed,
                "k_strategy": settings.k_strategy,
                "epoch": epoch,
                "stage": "finetune" if tune else "pretrain",
                "weights": agent.model.state_dict(),
            }
            tag = "final" if epoch == settings.rounds else f"ep{epoch}"
            path = checkpoints / f"kfpo_route_{tag}.pt"
            temp = path.with_suffix(".tmp")
            torch.save(blob, temp)
            temp.replace(path)
    if test:
        evaluate(settings, bm, agent.model, "test", settings.rounds, evaluations, run_dir)
