"""Deploy the decoder saved with a route scorer or the legacy greedy matcher."""

import json
import math
from datetime import datetime
from pathlib import Path

import torch

from benchmark.config import _make_network
from kfpo.features import make_encoder
from kfpo.kfpo_actor import KFPOActor, _GreedyActorDispatch
from kfpo.kfpo_model import PairScorer, PairScorerTuned

ROUTE_TEMPERATURES = {
    "logit": 1.0,
    "probability": 1.0,
    "sample": 0.05,
    "sequential": 0.01,
    "adaptive": 1.0,
}


def route_model(blob):
    from kfpo.route import RoutePolicy, ScaleRoute

    # Early route checkpoints used one-letter modes and stored the collection
    # temperature separately from the selected deployment temperature.
    modes = {
        "M": "logit", "P": "probability", "S": "sample", "A": "sequential", "N": "adaptive",
        "log": "logit", "prob": "probability",
    }
    decoder = modes.get(blob["mode"], blob["mode"])
    if decoder not in ROUTE_TEMPERATURES:
        raise ValueError("Unknown route decoder")
    temperature = blob.get("deploy_temperature", ROUTE_TEMPERATURES[decoder])
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Invalid deployment temperature")
    weights = blob["weights"]
    tuned = any(key.startswith("controller.") for key in weights)
    model = ScaleRoute() if tuned else RoutePolicy()
    model.load_state_dict(weights)
    return model.eval(), decoder, temperature


def _window_hour(cfg):
    """Use the same action stream for a given training seed and start hour."""
    if cfg.network_kind != "nyc" or not cfg.nyc_order_path or cfg.nyc_splits_dir:
        return 0
    path = Path(cfg.nyc_order_path)
    manifest = path.parent.parent / "manifest.json"
    if path.parent.name in ("train", "val", "test") and manifest.is_file():
        splits = json.loads(manifest.read_text(encoding="utf-8"))["splits"]
        for window in splits.get(path.parent.name, []):
            if Path(window["file"].replace("\\", "/")).name == path.name:
                return datetime.fromisoformat(window["start"]).hour
    try:
        return datetime.strptime(path.stem, "%Y-%m-%d_%H").hour
    except ValueError:
        return 0


def route_dispatch(cfg, model, decoder, temperature, seed):
    from kfpo.route import Dispatch

    action_seed = 190000 + 100 * seed + _window_hour(cfg)
    return Dispatch(cfg, model, decoder, temperature, action_seed)


def load_dispatch(checkpoint, device):
    blob = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "weights" in blob and "mode" in blob:
        if torch.device(device or "cpu").type != "cpu":
            raise ValueError("Route dispatch requires CPU evaluation")
        model, decoder, temperature = route_model(blob)
        seed = blob["seed"]
        return lambda cfg: route_dispatch(cfg, model, decoder, temperature, seed)

    state = blob["online"]
    config = blob["cfg"]
    width = blob["state_dim"]
    order = blob["order_dim"]
    extra = state["mlp.layers.0.weight"].shape[1] - width - order
    kwargs = {"extra_pair_dim": extra, "hidden": config["hidden"]}
    scorer = PairScorer
    if any(key.startswith("controller.") for key in state):
        scorer = PairScorerTuned
        kwargs["a_t_activation"] = config.get("a_t_activation", "softplus")
    model = scorer(width, order, **kwargs)
    model.load_state_dict(state)
    model.to(device).eval()
    candidates = blob.get("candidates", "all")

    def factory(cfg):
        network = _make_network(cfg)
        encoder = make_encoder(cfg, network)
        actor = KFPOActor(
            model,
            encoder,
            area=encoder.cfg.area,
            device=device,
            mode="greedy",
            candidates=candidates,
            use_knn=candidates == "neighbour",
            k_nearest=blob.get("k_nearest", 20),
            pair_extra_dim=extra,
            pickup_distance_threshold=cfg.pickup_distance_threshold,
            distance_fn=network.distance if cfg.pickup_distance_metric == "network" else None,
            coord_to_km=encoder.cfg.coord_to_km,
            network=network,
            network_distance_is_metres=cfg.network_kind in ("osmnx", "nyc"),
            allow_idle=cfg.allow_idle,
            dummy_price=config.get("dummy_price", "prob"),
            dummy_price_scale=config.get("dummy_price_scale", 1.0),
        )
        return _GreedyActorDispatch(actor, model)

    return factory
