"""Configuration entry point for separate KFPO pretraining and fine-tuning."""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union, get_args, get_origin, get_type_hints

import torch

from benchmark.config import BenchmarkConfig
from benchmark.training import evaluation_config
from iddqn.features import FeatureConfig
from kfpo.dispatch import ROUTE_TEMPERATURES
from kfpo.kfpo_agent import KFPOConfig
from kfpo.kfpo_model import PairScorer
from kfpo.train_kfpo import KFPOTrainer

GYM_ROOT = Path(__file__).resolve().parents[1]
META_KEY = "training_meta"


@dataclass
class TrainingSettings:
    pretrain_rounds: int = 50
    finetune_rounds: int = 25
    candidates: str = "all"
    k_nearest: int = 20
    torch_num_threads: int = 4


def _typed(value: Any, hint: Any, label: str) -> Any:
    """Validate JSON types without coercing booleans, strings or nulls."""
    origin, args = get_origin(hint), get_args(hint)
    if origin is Union:
        for option in args:
            try:
                return _typed(value, option, label)
            except ValueError:
                pass
        raise ValueError("%s has an invalid type or value" % label)
    if hint is type(None):
        if value is None:
            return value
    elif hint is object:
        if value is None:
            return value
        raise ValueError("%s is a runtime extension point; JSON only supports null" % label)
    elif hint is bool:
        if type(value) is bool:
            return value
    elif hint is int:
        if type(value) is int:
            return value
    elif hint is float:
        if type(value) in (int, float) and math.isfinite(value):
            return float(value)
    elif hint is str:
        if type(value) is str:
            return value
    elif origin is tuple:
        if len(args) == 2 and args[1] is Ellipsis and isinstance(value, (tuple, list)):
            return tuple(_typed(v, args[0], label) for v in value)
        if isinstance(value, (list, tuple)) and len(value) == len(args):
            return tuple(
                _typed(v, h, "%s[%d]" % (label, i)) for i, (v, h) in enumerate(zip(value, args))
            )
    raise ValueError("%s has an invalid type or value" % label)


def _section(cls: Any, values: Any, name: str) -> Any:
    if not isinstance(values, dict):
        raise ValueError("%s must be a JSON object" % name)
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError("unknown %s fields: %s" % (name, ", ".join(sorted(unknown))))
    hints = get_type_hints(cls)
    return cls(**{k: _typed(v, hints[k], "%s.%s" % (name, k)) for k, v in values.items()})


def _choice(value: Any, choices: Tuple[Any, ...], label: str) -> None:
    if value not in choices:
        raise ValueError("%s must be one of %s" % (label, choices))


def _validate(cfg: KFPOConfig, bm: BenchmarkConfig, settings: TrainingSettings) -> None:
    for name in (
        "batch_rows",
        "train_iters",
        "hidden",
        "episodes_per_rollout",
        "select_every",
        "temp_decay_steps",
        "steps_per_episode",
    ):
        if getattr(cfg, name) <= 0:
            raise ValueError("kfpo.%s must be positive" % name)
    for name in (
        "converge_rounds",
        "rows_per_epoch",
        "seed",
        "noise_total_episodes",
        "temp_total_episodes",
    ):
        if getattr(cfg, name) < 0:
            raise ValueError("kfpo.%s must be non-negative" % name)
    if cfg.seed >= 2**32:
        raise ValueError("kfpo.seed must be smaller than 2**32 (NumPy initialization)")
    for name in ("stage1_lr", "stage2_lr", "temp_start"):
        if getattr(cfg, name) <= 0:
            raise ValueError("kfpo.%s must be positive" % name)
    for name in (
        "kl_coef",
        "kl_guard",
        "entropy_coef",
        "anti_harm_coef",
        "anchor_coef",
        "grad_clip",
        "weight_decay",
        "lr_min",
        "noise_coef",
        "scale_floor",
        "dummy_price_scale",
    ):
        if getattr(cfg, name) < 0:
            raise ValueError("kfpo.%s must be non-negative" % name)
    if cfg.lr_min > min(cfg.stage1_lr, cfg.stage2_lr):
        raise ValueError("kfpo.lr_min cannot exceed either stage learning rate")
    for name in (
        "gamma",
        "epsilon_start",
        "epsilon_final",
        "noise_final_ratio",
        "K_endpoint_frac",
        "temp_anneal_frac",
    ):
        if not 0 <= getattr(cfg, name) <= 1:
            raise ValueError("kfpo.%s must be in [0, 1]" % name)
    for name in ("lr_decay", "epsilon_decay", "temp_decay", "noise_anneal_frac"):
        if not 0 < getattr(cfg, name) <= 1:
            raise ValueError("kfpo.%s must be in (0, 1]" % name)
    if cfg.epsilon_final > cfg.epsilon_start:
        raise ValueError("epsilon_final cannot exceed epsilon_start")
    if not 0 <= cfg.clip_epsilon < 1 or cfg.clip_ceil < 0 or cfg.kl_guard_boost < 1:
        raise ValueError("invalid clipping or KL-guard settings")
    if cfg.steps_per_episode != cfg.train_iters:
        raise ValueError(
            "steps_per_episode must equal train_iters (the learning-rate schedule unit)"
        )
    if cfg.k_strategy not in ("ospo", "grpo", "random"):
        prefix, sep, suffix = cfg.k_strategy.partition(":")
        if prefix != "fixed" or sep != ":" or not suffix.isdecimal():
            raise ValueError(
                "k_strategy must be ospo, grpo, random or fixed:<non-negative integer>"
            )
    enums = {
        "collect_mode": ("sample", "match"),
        "noise_kind": ("none", "std", "bsc"),
        "noise_decay_mode": ("none", "linear"),
        "temp_mode": ("exponential", "linear"),
        "a_t_activation": ("softplus", "tanh_plus_1"),
        "K_sample_unit": ("episode", "batch"),
        "K_random_law": ("mixed", "log_uniform", "uniform"),
        "lr_decay_unit": ("episode", "step"),
        "select_metric": ("train_return", "val_greedy"),
        "kl_reference": ("best", "behaviour", "none"),
        "norm_mode": ("fleet", "batch", "none"),
        "norm_variant": ("all_vehicles", "served_only", "pooled"),
        "norm_scope": ("per_step", "whole"),
        "dispersion_direction": ("reward_to_go", "forward"),
        "pair_extra_dim": (0, 2),
        "device": ("cpu", "cuda", "mps"),
        "dummy_price": (
            "prob",
            "const",
            "scale",
            "odds",
            "logprob",
            "maxreal",
            "excess",
            "excess_scale",
            "excess_alpha",
        ),
    }
    for name, choices in enums.items():
        _choice(getattr(cfg, name), choices, "kfpo." + name)
    for name in ("pretrain_rounds", "finetune_rounds", "k_nearest", "torch_num_threads"):
        if getattr(settings, name) <= 0:
            raise ValueError("training.%s must be positive" % name)
    _choice(settings.candidates, ("all", "neighbour"), "training.candidates")
    for name in (
        "num_drivers",
        "driver_capacity",
        "passengers_per_order",
        "max_party_size",
        "relocation_neighbours_k",
        "horizon",
        "dt",
        "speed_kmh",
    ):
        if getattr(bm, name) <= 0:
            raise ValueError("benchmark.%s must be positive" % name)
    for name in (
        "num_orders",
        "seed",
        "nyc_perturb_od_radius_km",
        "assignment_bonus",
        "revenue_coef",
        "service_time_coef",
        "detour_coef",
        "empty_move_penalty",
        "idle_penalty",
    ):
        if getattr(bm, name) < 0:
            raise ValueError("benchmark.%s must be non-negative" % name)
    for name in ("order_timeout", "pickup_distance_threshold", "nyc_order_limit"):
        if getattr(bm, name) is not None and getattr(bm, name) < 0:
            raise ValueError("benchmark.%s must be null or non-negative" % name)
    if bm.area[0] >= bm.area[2] or bm.area[1] >= bm.area[3] or min(bm.relocation_grid) <= 0:
        raise ValueError("invalid benchmark area or relocation_grid")
    for name, choices in {
        "network_kind": ("nyc", "osmnx", "manhattan", "euclidean"),
        "arrival": ("uniform", "poisson", "peak"),
        "nyc_split": ("train", "val", "test"),
        "pickup_distance_metric": ("euclidean", "network"),
        "relocation_adjacency": (4, 8),
    }.items():
        _choice(getattr(bm, name), choices, "benchmark." + name)


def _path(value: str) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else GYM_ROOT / path).resolve()


def _read_config(path: Path) -> Dict[str, Any]:
    def unique(pairs: Any) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for key, value in pairs:
            if key in out:
                raise ValueError("duplicate JSON field: " + key)
            out[key] = value
        return out

    with path.open(encoding="utf-8") as stream:
        doc = json.load(stream, object_pairs_hook=unique)
    if not isinstance(doc, dict):
        raise ValueError("config must be a JSON object")
    return doc


def _legacy_config(doc: Dict[str, Any]) -> Tuple[KFPOConfig, BenchmarkConfig, TrainingSettings]:
    if set(doc) != {"kfpo", "benchmark", "training"}:
        raise ValueError("config must contain exactly kfpo, benchmark and training objects")
    cfg = _section(KFPOConfig, doc["kfpo"], "kfpo")
    if "steps_per_episode" not in doc["kfpo"]:
        cfg.steps_per_episode = cfg.train_iters
    bm = _section(BenchmarkConfig, doc["benchmark"], "benchmark")
    settings = _section(TrainingSettings, doc["training"], "training")
    return cfg, bm, settings


def _counter(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("%s must be a non-negative integer" % label)
    return value


def _source(
    path: Path, cfg: KFPOConfig, bm: BenchmarkConfig, init_episodes: Optional[int]
) -> Dict[str, Any]:
    blob = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(blob, dict) or not isinstance(blob.get("online"), dict):
        raise ValueError("fine-tuning requires a checkpoint with an online stage-1 state_dict")
    sd = blob["online"]
    if any(str(name).startswith("controller.") for name in sd):
        raise ValueError("checkpoint has controller weights: stage-2 continuation is not supported")
    meta = blob.get(META_KEY, {})
    if not isinstance(meta, dict):
        raise ValueError("checkpoint training_meta must be an object")
    if meta and meta.get("schema_version") != 1:
        raise ValueError("unsupported checkpoint training_meta schema_version")
    stage = meta.get("stage", blob.get("stage"))
    if stage not in (None, "stage1", "pretrain"):
        raise ValueError("fine-tuning requires a stage-1/pretrain checkpoint")
    next_episode = meta.get("next_episode", blob.get("next_episode"))
    if next_episode is None:
        if init_episodes is None:
            raise ValueError(
                "source episode clock is unknown; specify --init-episodes for legacy weights"
            )
        next_episode = init_episodes
    next_episode = _counter(next_episode, "source next_episode")
    if init_episodes is not None and _counter(init_episodes, "--init-episodes") != next_episode:
        raise ValueError("--init-episodes disagrees with the checkpoint episode clock")
    feature_cfg = FeatureConfig(area=bm.area, max_capacity=bm.driver_capacity)
    for name, expected in (
        ("state_dim", feature_cfg.driver_dim),
        ("order_dim", feature_cfg.order_dim),
    ):
        if blob.get(name) != expected:
            raise ValueError("source %s does not match the current feature encoder" % name)
    # Validate every backbone/head tensor before constructing an environment,
    # including during --dry-run.  Preserve the RNG for actual initialization.
    with torch.random.fork_rng(devices=[]):
        probe = PairScorer(
            feature_cfg.driver_dim,
            feature_cfg.order_dim,
            cfg.hidden,
            extra_pair_dim=cfg.pair_extra_dim,
        )
        probe.load_state_dict(sd, strict=True)
    global_step = meta.get("global_step", blob.get("global_step"))
    scope = meta.get("global_step_scope", "cumulative")
    if global_step is None:
        global_step, scope = 0, "stage_local_unknown_source"
    return {
        "blob": blob,
        "next_episode": next_episode,
        "global_step": _counter(global_step, "source global_step"),
        "global_step_scope": scope,
    }


class _AbsoluteTemperatureView:
    """Expose an absolute-episode API without changing the inner local clock."""

    def __init__(self, schedule: Any, offset: int):
        self._schedule, self._offset = schedule, offset

    def temperature(self, episode: int) -> float:
        return self._schedule.temperature(max(int(episode) - self._offset, 0))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._schedule, name)


class _PhaseExplorer:
    """Keep actor-temperature and noise-temperature on the same episode clock."""

    def __init__(self, explorer: Any, offset: int):
        self._inner, self._offset = explorer, offset
        self.schedule = (
            None
            if explorer.schedule is None
            else _AbsoluteTemperatureView(explorer.schedule, offset)
        )

    @property
    def episode_override(self) -> Optional[int]:
        value = self._inner.episode_override
        return None if value is None else value + self._offset

    @episode_override.setter
    def episode_override(self, value: Optional[int]) -> None:
        self._inner.episode_override = None if value is None else max(int(value) - self._offset, 0)

    def __call__(self, probs: Any, legal: Any, dummy_mask: Any = None, step: int = 0) -> Any:
        local = self._inner.episode_override
        if local is None:
            raise RuntimeError("training exploration requires an explicit episode clock")
        return self._inner(probs, legal, dummy_mask=dummy_mask, step=local)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class ConfigTrainer(KFPOTrainer):
    """Add initialization provenance and phase counters to ordinary weights."""

    def configure_phase(
        self, stage: str, rounds: int, source: Optional[Path], source_info: Optional[Dict[str, Any]]
    ) -> None:
        self._phase_stage, self._phase_rounds = stage, rounds
        self._phase_completed = 0
        self._source_path = str(source) if source is not None else None
        self._source_score = None
        self._global_step_scope = "cumulative"
        if source_info is not None:
            self.agent.model.load_state_dict(source_info["blob"]["online"], strict=True)
            self._next_episode = source_info["next_episode"]
            self.global_step = source_info["global_step"]
            self._global_step_scope = source_info["global_step_scope"]
            score = source_info["blob"].get("best_score")
            self._source_score = (
                score if score is None or math.isfinite(float(score)) else str(score)
            )
            self.agent.best_score = float("-inf")
            self.agent.best_model = None
        self._episode_offset = self._next_episode
        count = rounds * self.cfg.episodes_per_rollout
        raw = self.noise_explorer
        raw.set_episode_budget(count)
        if raw.schedule is not None:
            raw.schedule.total_episodes = count
        wrapped = _PhaseExplorer(raw, self._episode_offset)
        self.noise_explorer = self.actor.noise_explorer = wrapped

    def phase_metadata(self) -> Dict[str, Any]:
        completed = (
            self.completed_stage1_rounds
            if self._phase_stage == "pretrain"
            else self._phase_completed
        )
        return {
            "schema_version": 1,
            "stage": self._phase_stage,
            "next_episode": self._next_episode,
            "global_step": self.global_step,
            "global_step_scope": self._global_step_scope,
            "completed_rounds": completed,
            "episode_offset": self._episode_offset,
            "planned_rounds": self._phase_rounds,
            "planned_stage_episodes": self._phase_rounds * self.cfg.episodes_per_rollout,
            "planned_total_episodes": self._episode_offset
            + self._phase_rounds * self.cfg.episodes_per_rollout,
            "clocks": {
                "env_seed": "absolute_episode",
                "epsilon": "absolute_episode",
                "noise": "stage_episode",
                "temperature": "stage_episode",
            },
            "initialization": "random" if self._source_path is None else "stage1_online_weights",
            "source_checkpoint": self._source_path,
            "source_best_score_provenance_only": self._source_score,
            "best_score_policy": "new_phase_measurements; source online is initial stage2 KL reference",
            "resumable": False,
        }

    def save(self, tag: str) -> str:
        if tag.startswith("stage2_round"):
            self._phase_completed = int(tag[len("stage2_round") :])
        path = Path(self.ckpt_dir) / ("kfpo_%s.pt" % tag)
        blob = {
            "online": self.agent.model.state_dict(),
            "state_dim": self.encoder.cfg.driver_dim,
            "order_dim": self.encoder.cfg.order_dim,
            "cfg": asdict(self.cfg),
            "candidates": self.candidates,
            "k_nearest": self.k_nearest,
            "bm": asdict(self.bm),
            META_KEY: self.phase_metadata(),
        }
        if self.agent.best_model is not None:
            blob["best"] = self.agent.best_model.state_dict()
            blob["best_score"] = float(self.agent.best_score)
        temporary = path.with_suffix(".pt.tmp")
        torch.save(blob, str(temporary))
        os.replace(str(temporary), str(path))
        return str(path)


def _run_route(doc, args, run_dir):
    from kfpo.train_route import RouteSettings, prepare, train

    if set(doc) != {"route", "benchmark"}:
        raise ValueError("Route config requires route and benchmark objects")
    settings = _section(RouteSettings, doc["route"], "route")
    bm = _section(BenchmarkConfig, doc["benchmark"], "benchmark")
    if args.device not in (None, "cpu") or args.init_episodes is not None:
        raise ValueError("Route training runs on CPU and reads the episode offset from the scorer")
    if (args.stage == "finetune") != (args.checkpoint is not None):
        raise ValueError("Supply --checkpoint only for fine-tuning, where it is required")
    if run_dir.exists() and (not run_dir.is_dir() or any(run_dir.iterdir())):
        raise ValueError("--run-dir must be new or empty")
    if args.checkpoint is not None:
        args.checkpoint = _path(args.checkpoint)
    cfg, parent = prepare(settings, bm, args)
    _validate(cfg, bm, TrainingSettings())
    if args.dry_run:
        print(json.dumps({"route": asdict(settings), "benchmark": asdict(bm)}, indent=2))
        return 0
    os.chdir(str(GYM_ROOT))
    train(settings, bm, cfg, parent, run_dir, args.test)
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    parser.add_argument("--stage", required=True, choices=("pretrain", "finetune"))
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--checkpoint", help="Stage-1 online weights for a new fine-tuning run")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--decoder", choices=tuple(ROUTE_TEMPERATURES), help="Route policy only")
    parser.add_argument("--k-strategy", help="ospo, fixed:K, random or grpo")
    parser.add_argument("--seed", type=int, help="Training seed")
    parser.add_argument("--rounds", type=int, help="Override the selected stage's round budget")
    parser.add_argument(
        "--init-episodes",
        type=int,
        help="Required only when a legacy source has no episode metadata",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print settings without creating an environment or run",
    )
    parser.add_argument(
        "--test", action="store_true", help="Evaluate the final policy on the test split"
    )
    return parser


def main(argv: Optional[Any] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        config_path, run_dir = _path(args.config), _path(args.run_dir)
        doc = _read_config(config_path)
        if "route" in doc:
            return _run_route(doc, args, run_dir)
        if args.decoder is not None:
            raise ValueError("--decoder requires --config kfpo/route.json")
        cfg, bm, settings = _legacy_config(doc)
        if args.k_strategy is not None:
            cfg.k_strategy = args.k_strategy
        if args.seed is not None:
            cfg.seed = args.seed
        if args.device is not None:
            cfg.device = args.device
        _validate(cfg, bm, settings)
        if bm.network_kind == "nyc" and bm.nyc_split != "train":
            raise ValueError("Training requires nyc_split=train")
        rounds = (
            args.rounds if args.rounds is not None else getattr(settings, args.stage + "_rounds")
        )
        if rounds <= 0:
            raise ValueError("the selected stage must have a positive round budget")
        if args.stage == "pretrain" and (
            args.checkpoint is not None or args.init_episodes is not None
        ):
            raise ValueError(
                "pretrain starts from random weights; checkpoint/init-episodes are fine-tuning options"
            )
        if args.stage == "finetune" and args.checkpoint is None:
            raise ValueError("finetune requires --checkpoint with stage-1 weights")
        if args.stage == "finetune" and cfg.select_metric != "train_return":
            raise ValueError(
                "the stage-2 trainer supports select_metric=train_return; val_greedy is stage-1 only"
            )
        source_path = _path(args.checkpoint) if args.checkpoint is not None else None
        source_info = (
            _source(source_path, cfg, bm, args.init_episodes) if source_path is not None else None
        )
        if run_dir.exists() and (not run_dir.is_dir() or any(run_dir.iterdir())):
            raise ValueError("--run-dir must be new or empty; overwrite/resume is not supported")
        offset = source_info["next_episode"] if source_info is not None else 0
        count = rounds * cfg.episodes_per_rollout
        cfg.noise_total_episodes = cfg.temp_total_episodes = count
        effective = {
            "kfpo": asdict(cfg),
            "benchmark": asdict(bm),
            "training": asdict(settings),
            "execution": {
                "stage": args.stage,
                "rounds": rounds,
                "config_path": str(config_path),
                "gym_root": str(GYM_ROOT),
                "run_dir": str(run_dir),
                "checkpoint": str(source_path) if source_path else None,
                "episode_offset": offset,
                "planned_stage_episodes": count,
                "planned_total_episodes": offset + count,
                "clocks": {
                    "env_seed": "absolute_episode",
                    "epsilon": "absolute_episode",
                    "noise": "stage_episode",
                    "temperature": "stage_episode",
                },
                "initialization": "random" if source_path is None else "stage1_online_weights",
                "resumable": False,
            },
        }
        print(json.dumps(effective, indent=2, allow_nan=False))
        if args.dry_run:
            return 0
        if cfg.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        if cfg.device == "mps" and not (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ):
            raise ValueError("MPS was requested but is unavailable")
        torch.set_num_threads(settings.torch_num_threads)
        # All relative data paths in JSON and in downstream benchmark code are
        # rooted at Gym, independent of the shell's working directory.
        os.chdir(str(GYM_ROOT))
        evaluation_config(bm, "val", cfg.select_hour)
        run_dir.mkdir(parents=True, exist_ok=True)
        with (run_dir / "config.json").open("x", encoding="utf-8") as stream:
            # Keep the public config reusable as --config for a new run.  The
            # resolved execution choices belong in a separate provenance file.
            reusable = {name: effective[name] for name in ("kfpo", "benchmark", "training")}
            reusable["training"] = dict(reusable["training"])
            reusable["training"][args.stage + "_rounds"] = rounds
            json.dump(reusable, stream, indent=2, allow_nan=False)
        with (run_dir / "effective_config.json").open("x", encoding="utf-8") as stream:
            json.dump(effective, stream, indent=2, allow_nan=False)
        trainer = ConfigTrainer(
            cfg, bm, str(run_dir), candidates=settings.candidates, k_nearest=settings.k_nearest
        )
        trainer.configure_phase(args.stage, rounds, source_path, source_info)
        if args.stage == "pretrain":
            trainer.train_stage1(rounds)
            trainer.save("stage1_final")
        else:
            trainer.train_stage2(rounds)
            trainer._phase_completed = rounds
            trainer.save("final")
        if not trainer.eval_rows or trainer.eval_rows[-1]["global_step"] != trainer.global_step:
            trainer.evaluate()
        if args.test:
            trainer.evaluate("test")
        with (run_dir / "training_meta.json").open("w", encoding="utf-8") as stream:
            json.dump(trainer.phase_metadata(), stream, indent=2, allow_nan=False)
        return 0
    except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
