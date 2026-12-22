"""KFPO rollout collection and two-stage optimization."""

from __future__ import annotations

import csv
import os
from typing import Dict, List, Tuple

import numpy as np
import torch

from benchmark.config import BenchmarkConfig, make_benchmark_env
from kfpo.features import make_encoder
from kfpo.kfpo_actor import PAIR_EXTRA_DIM, KFPOActor, _GreedyActorDispatch
from kfpo.kfpo_agent import KFPOAgent, KFPOConfig
from kfpo.kfpo_buffer import RolloutBuffer, record_from_debug
from kfpo.kfpo_explore import ProbNoiseExplorer
from kfpo.kfpo_model import PairScorer, PairScorerTuned


def _write_csv(path: str, rows: List[Dict]) -> None:
    """Write rows to CSV with a header covering every key seen in any row."""

    if not rows:
        return
    keys: List[str] = []
    for row in rows:
        for k in row:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


class KFPOTrainer:
    """Collects fleet rollouts, trains stage 1, then finetunes the scale head."""

    def __init__(
        self,
        cfg: KFPOConfig,
        bm: BenchmarkConfig,
        run_dir: str,
        candidates: str = "all",
        k_nearest: int = 20,
    ):
        self.candidates = candidates
        self.k_nearest = k_nearest
        self.cfg = cfg
        self.bm = bm
        self.run_dir = run_dir
        self.ckpt_dir = os.path.join(run_dir, "checkpoints")
        os.makedirs(self.ckpt_dir, exist_ok=True)

        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        self.env = make_benchmark_env(bm)

        self.encoder = make_encoder(bm, self.env.network)
        self.area = self.encoder.cfg.area
        self.device = torch.device(cfg.device)
        self.global_step = 0
        self.completed_stage1_rounds = 0
        self._next_episode = 0
        self.train_rows: List[Dict] = []
        self.eval_rows: List[Dict] = []
        self._rng = np.random.default_rng(cfg.seed)

        pair_extra_dim = int(cfg.pair_extra_dim)
        if pair_extra_dim not in (0, PAIR_EXTRA_DIM):
            raise ValueError(
                "pair_extra_dim must be 0 (off) or %d (the encoder's width); "
                "got %d" % (PAIR_EXTRA_DIM, pair_extra_dim)
            )

        net = PairScorer(
            state_dim=self.encoder.cfg.driver_dim,
            order_dim=self.encoder.cfg.order_dim,
            hidden=cfg.hidden,
            extra_pair_dim=pair_extra_dim,
        )
        self.agent = KFPOAgent(self.encoder.cfg.driver_dim, self.encoder.cfg.order_dim, cfg, net)
        self.actor = KFPOActor(
            self.agent.model,
            self.encoder,
            area=self.area,
            device=cfg.device,
            mode=cfg.collect_mode,
            epsilon=cfg.epsilon_start,
            use_knn=(candidates == "neighbour"),
            k_nearest=k_nearest,
            pickup_distance_threshold=bm.pickup_distance_threshold,
            coord_to_km=self.encoder.cfg.coord_to_km,
            network_distance_is_metres=bm.network_kind in ("osmnx", "nyc"),
            pair_extra_dim=pair_extra_dim,
            allow_idle=bm.allow_idle,
            candidates=candidates,
            # The matcher's decline price, from the same config the run
            # records -- so a screen of one rule cannot silently run another.
            dummy_price=str(getattr(cfg, "dummy_price", "prob")),
            dummy_price_scale=float(getattr(cfg, "dummy_price_scale", 1.0)),
            network=self.env.network,
            distance_fn=self.env.network.distance
            if bm.pickup_distance_metric == "network"
            else None,
            noise_explorer=ProbNoiseExplorer.from_config(cfg, seed=int(cfg.seed) + 7919),
        )
        # Kept on the trainer because ``collect`` reads its schedule to set the
        # per-episode temperature, and the run's log reports its realised scale.
        self.noise_explorer = self.actor.noise_explorer

    def collect(self, episode: int) -> Tuple[Dict[str, float], RolloutBuffer]:
        """Run one episode under the configured behaviour policy."""
        cfg = self.cfg
        if self.noise_explorer is not None:
            self.noise_explorer.episode_override = int(episode)
        self.actor.mode = str(getattr(cfg, "collect_mode", "match"))
        if self.actor.mode == "greedy":
            self.actor.epsilon = 0.0
        else:
            self.actor.epsilon = max(
                cfg.epsilon_final, cfg.epsilon_start * (cfg.epsilon_decay**episode)
            )
        if self.noise_explorer is not None and self.noise_explorer.schedule is not None:
            self.actor.temperature_override = self.noise_explorer.schedule.temperature(episode)
        else:
            self.actor.temperature_override = None
        buffer = RolloutBuffer(gamma=cfg.gamma)
        obs, _ = self.env.reset(seed=self.bm.seed + episode)
        ep_reward = 0.0
        steps = 0

        while True:
            actions, debug = self.actor.act(
                obs, explore_step=self.global_step, rng=self.actor_rng(), record=True
            )
            nobs, rew, dones, info = self.env.step(actions)
            ep_reward += float(sum(rew.values()))
            buffer.add(
                record_from_debug(
                    debug,
                    obs,
                    rew,
                    self.encoder,
                    device=self.device,
                )
            )
            obs = nobs
            self.global_step += 1
            steps += 1
            if dones["__all__"]:
                break

        return {"steps": steps, "ep_reward": ep_reward, "buffer_len": len(buffer)}, buffer

    def actor_rng(self) -> np.random.Generator:
        """Single RNG shared by action sampling and conflict resolution."""
        return self._rng

    # ---------------------------------------------------------------- stage 1
    def train_stage1(self, num_rounds: int) -> None:
        """Alternate rollout collection and KFPO updates for stage 1."""
        if self.agent.best_score == float("-inf"):
            self.agent.update_best(float("-inf"))
        for rnd in range(self.completed_stage1_rounds, num_rounds):
            updates = 0
            total = {"ep_reward": 0.0, "steps": 0}
            for _ in range(self.cfg.episodes_per_rollout):
                if self.cfg.kl_reference == "behaviour":
                    self.agent.snapshot_behaviour()
                ep = self._next_episode
                self._next_episode += 1
                stats, buffer = self.collect(ep)
                total["ep_reward"] += stats["ep_reward"]
                total["steps"] += stats["steps"]
                upd = self.agent.train_from_buffer(buffer)
                updates += int(upd["n_updates"])
            mean_reward = total["ep_reward"] / max(self.cfg.episodes_per_rollout, 1)
            select = str(getattr(self.cfg, "select_metric", "train_return"))
            every = max(int(getattr(self.cfg, "select_every", 5) or 5), 1)
            scored_this_round = True
            select_score = mean_reward
            if select == "val_greedy":
                scored_this_round = (rnd + 1) % every == 0 or rnd + 1 == num_rounds
                if scored_this_round:
                    score = self.val_score()
                    if score == score:  # not nan
                        select_score = score
                    else:
                        scored_this_round = False
                        print(
                            "[stage1] round %3d: val window unavailable, "
                            "pi+ not re-scored this round" % rnd,
                            flush=True,
                        )
            # Algorithm 1: pi+ <- pi_theta when the current policy is better.
            improved = self.agent.update_best(select_score) if scored_this_round else False
            no_improve = 0 if improved else getattr(self, "_no_improve", 0) + 1
            self._no_improve = no_improve
            _converge = int(getattr(self.cfg, "converge_rounds", 0) or 0)
            row = {
                "round": rnd + 1,
                "round_updates": updates,
                "global_step": self.global_step,
                "epsilon": self.actor.epsilon,
                "noise_scale": float(getattr(self.actor, "last_noise_scale", 0.0)),
                "temperature": float(
                    1.0
                    if self.actor.temperature_override is None
                    else self.actor.temperature_override
                ),
                "ep_reward": mean_reward,
                "steps": total["steps"],
                "best_score": self.agent.best_score,
                "best_updated": int(improved),
                "select_score": select_score,
            }
            row.update(upd)
            self.train_rows.append(row)
            _write_csv(os.path.join(self.run_dir, "train_log.csv"), self.train_rows)
            print(
                "[stage1] round %3d  ep_reward %10.2f  k=%s  kl %s  "
                "anchor %s  clip %s  gnorm %s  last_episode_updates %d/%d  lr %.2e  "
                "T %.4f  nscale %.3e"
                % (
                    rnd + 1,
                    row["ep_reward"],
                    upd.get("k_mean", 0.0),
                    _fmt_sci(upd.get("kl")),
                    _fmt_sci(upd.get("anchor")),
                    _fmt3(upd.get("clip_frac")),
                    _fmt_sci(upd.get("grad_norm")),
                    int(upd.get("n_updates", 0.0)),
                    int(upd.get("n_updates", 0.0) + upd.get("n_skipped", 0.0)),
                    upd.get("lr", 0.0),
                    row["temperature"],
                    row["noise_scale"],
                ),
                flush=True,
            )
            if not updates:
                print(
                    "[stage1] round %3d: NO GRADIENT STEP (all %d mini-batches "
                    "skipped) -- the policy is frozen this round"
                    % (rnd + 1, self.cfg.train_iters * self.cfg.episodes_per_rollout),
                    flush=True,
                )
            self.completed_stage1_rounds = rnd + 1
            if (rnd + 1) % self.cfg.select_every == 0:
                if select != "val_greedy":
                    self.evaluate()
                self.save(f"stage1_round{rnd + 1:04d}")
            if _converge > 0 and no_improve >= _converge:
                print(
                    "[stage1] early stop at round %d: %d consecutive rounds "
                    "without improving the best checkpoint (--converge-rounds %d)"
                    % (rnd + 1, no_improve, _converge),
                    flush=True,
                )
                break

    # ---------------------------------------------------------------- stage 2
    def train_stage2(self, num_rounds: int) -> None:
        """Freeze the stage-1 scorer and learn the fleet-wide scale only."""
        tuned = PairScorerTuned(
            state_dim=self.encoder.cfg.driver_dim,
            order_dim=self.encoder.cfg.order_dim,
            hidden=self.cfg.hidden,
            extra_pair_dim=int(self.cfg.pair_extra_dim),
            a_t_activation=self.cfg.a_t_activation,
        )
        self.agent.build_stage2(tuned)
        self.actor.net = self.agent.model
        self.agent.snapshot_best()

        for rnd in range(num_rounds):
            updates = 0
            total = {"ep_reward": 0.0}
            for _ in range(self.cfg.episodes_per_rollout):
                ep = self._next_episode
                self._next_episode += 1
                if self.cfg.kl_reference == "behaviour":
                    self.agent.snapshot_behaviour()
                stats, buffer = self.collect(ep)
                total["ep_reward"] += stats["ep_reward"]
                upd = self.agent.train_from_buffer(buffer)
                updates += int(upd["n_updates"])
            mean_reward = total["ep_reward"] / max(self.cfg.episodes_per_rollout, 1)
            improved = self.agent.update_best(mean_reward)
            row = {
                "round": rnd + 1,
                "round_updates": updates,
                "global_step": self.global_step,
                "ep_reward": mean_reward,
                "best_score": self.agent.best_score,
                "best_updated": int(improved),
            }
            row.update(upd)
            self.train_rows.append(row)
            _write_csv(os.path.join(self.run_dir, "train_log.csv"), self.train_rows)
            print(
                "[stage2] round %3d  ep_reward %10.2f  k=%s"
                % (rnd + 1, row["ep_reward"], upd.get("k_mean", 0.0)),
                flush=True,
            )
            if (rnd + 1) % self.cfg.select_every == 0:
                self.evaluate()
                self.save(f"stage2_round{rnd + 1:04d}")

    def val_score(self) -> float:
        return self.evaluate("val")["total_reward"]

    def evaluate(self, tag="val"):
        from benchmark.runner import run_episode
        from benchmark.training import evaluation_config

        cfg = evaluation_config(self.bm, tag, self.cfg.select_hour)
        dispatch = _GreedyActorDispatch(self.actor, self.agent.model)
        name = f"kfpo_{tag}_step{self.global_step}"
        summary, _ = run_episode(
            dispatch, name, cfg, out_dir=os.path.join(self.run_dir, "eval_details"), verbose=False
        )
        row = {
            "split": tag,
            "global_step": self.global_step,
            "total_reward": summary["total_reward"],
            "service_rate": summary["service_rate"],
        }
        self.eval_rows.append(row)
        _write_csv(os.path.join(self.run_dir, "eval_log.csv"), self.eval_rows)
        print(f"[{tag}] reward {row['total_reward']:.2f}", flush=True)
        return row


def _fmt_sci(v) -> str:
    """Format a diagnostic, or ``n/a`` when there is nothing to report."""

    return "n/a" if v is None else "%.3e" % float(v)


def _fmt3(v) -> str:
    return "n/a" if v is None else "%.3f" % float(v)
