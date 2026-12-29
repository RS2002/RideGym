"""Deterministic deployment of either stage through the benchmark runner."""

from dataclasses import fields

import torch

from .assignment import AssignmentInputs, AssignmentTripleBERT
from .features import Encoder
from .matching import solve_matching
from .model import ModelConfig, TripleBERT


def dispatch_actions(state, assignments):
    return {
        driver: {"orders": [state.order_ids[j]] if j >= 0 else []}
        for driver, j in zip(state.driver_ids, assignments)
    }


def encoder_for(cfg, env, model, features):
    if not cfg.allow_idle:
        raise ValueError("Triple-BERT requires allow_idle=True for its private dummy actions")
    area = getattr(env.network, "bounds", cfg.area)
    encoder = AssignmentInputs if isinstance(model, AssignmentTripleBERT) else Encoder
    return encoder(cfg, model.cfg, area, env.network, features)


class Dispatcher:
    def __init__(self, cfg, model, finetune, features):
        self.cfg = cfg
        self.model = model.eval()
        self.device = model.dummy_trip.device
        self.finetune = finetune
        self.features = features

    def bind_env(self, env):
        self.env = env
        self.encoder = encoder_for(self.cfg, env, self.model, self.features)

    @torch.no_grad()
    def act(self, observations):
        state = self.encoder.encode(observations, self.env, finetune=self.finetune)
        inputs = state.tensors(self.device)
        if self.finetune:
            out = self.model.context(inputs)
            scores = self.model.deployment_scores(out)
        else:
            scores = self.model.local_q(inputs)
        assignments = solve_matching(scores.cpu().numpy(), state.legal)
        self.last_assignment_distances = {}
        for driver, j in zip(state.driver_ids, assignments):
            if j >= 0:
                oid = state.order_ids[j]
                self.last_assignment_distances[oid] = self.env.network.distance(
                    self.env.orders[oid].origin, observations[driver]["self"]["location"]
                )
        return dispatch_actions(state, assignments)


def architecture(blob):
    values = blob["model_config"]
    if values.get("qk_normalization", "square_l2") != "square_l2":
        raise ValueError("Expected a square/L2 checkpoint")
    return ModelConfig(**{f.name: values[f.name] for f in fields(ModelConfig)})


def load_dispatch(checkpoint, device):
    blob = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if blob["stage"] not in ("pretrain", "finetune"):
        raise ValueError("Unknown Triple-BERT stage")
    finetune = blob["stage"] == "finetune"
    variant = blob.get("variant", "standard")
    if variant == "assignment_interpolated_half" and finetune:
        model = AssignmentTripleBERT(architecture(blob))
    elif variant == "standard":
        model = TripleBERT(architecture(blob), finetune=finetune)
    else:
        raise ValueError(f"Unsupported Triple-BERT variant {variant!r} for {blob['stage']}")
    model.load_state_dict(blob["model"], strict=True)
    model.to(device).eval()
    features = blob["feature_config"]
    return lambda cfg: Dispatcher(cfg, model, finetune, features)
