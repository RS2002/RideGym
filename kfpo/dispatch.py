"""Greedy, noise-free KFPO checkpoint evaluation."""

import torch

from benchmark.config import _make_network
from kfpo.features import make_encoder
from kfpo.kfpo_actor import KFPOActor, _GreedyActorDispatch
from kfpo.kfpo_model import PairScorer, PairScorerTuned


def load_dispatch(checkpoint, device):
    blob = torch.load(checkpoint, map_location="cpu", weights_only=True)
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
