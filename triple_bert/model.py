"""Shared vehicle, order and map encoders and a six-key actor with twin critics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence


@dataclass(frozen=True)
class ModelConfig:
    hidden: int = 64
    heads: int = 4
    layers: int = 3
    ff_mult: int = 4
    qk_dim: int = 256
    lstm_hidden: int = 32
    pool_heads: int = 4
    dropout: float = 0.0
    grid_h: int = 8
    grid_w: int = 8
    map_history: int = 2

    @property
    def map_channels(self):
        return 2 + 3 * (self.map_history + 1)


SERVICE = (0.0, 4.0, 12.0)
DETOUR = (0.0, 6.0)


def _transformer(width: int, cfg: ModelConfig) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        d_model=width,
        nhead=cfg.heads,
        dim_feedforward=cfg.ff_mult * width,
        dropout=cfg.dropout,
        activation="gelu",
        batch_first=True,
    )
    # Ragged states are evaluated individually, so nested tensors add no value.
    return nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)


class AttentiveFeatures(nn.Module):
    """Feature normalization, adaptive reweighting, and an MLP."""

    def __init__(self, inputs: int, outputs: int):
        super().__init__()
        self.norm = nn.LayerNorm(inputs)
        self.attention = nn.Sequential(
            nn.Linear(inputs, inputs), nn.GELU(), nn.Linear(inputs, inputs)
        )
        self.mlp = nn.Sequential(nn.Linear(inputs, outputs), nn.GELU(), nn.Linear(outputs, outputs))

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm(x)
        return self.mlp(x * self.attention(x))


class VehicleEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.static = AttentiveFeatures(10, cfg.hidden)
        self.route_norm = nn.LayerNorm(7)
        self.route = nn.LSTM(7, cfg.lstm_hidden, batch_first=True, bidirectional=True)
        self.fuse = nn.Sequential(
            nn.Linear(cfg.hidden + 2 * cfg.lstm_hidden, cfg.hidden),
            nn.GELU(),
            nn.Linear(cfg.hidden, cfg.hidden),
        )
        self.route_width = 2 * cfg.lstm_hidden

    def forward(self, drivers: Tensor, seq: Tensor, mask: Tensor) -> Tensor:
        n = drivers.shape[0]
        if seq.ndim != 3 or seq.shape[0] != n or seq.shape[-1] != 7:
            raise ValueError("driver_seq must have shape [N,L,7]")
        if mask.shape != seq.shape[:2]:
            raise ValueError("driver_mask must have shape [N,L]")
        static = self.static(drivers)
        routes = drivers.new_zeros((n, self.route_width))
        lengths = mask.bool().sum(dim=1)
        active = torch.nonzero(lengths > 0, as_tuple=False).flatten()
        if active.numel():
            # Compact each route by its boolean mask, including masks that are
            # not a contiguous prefix; padding values never enter the LSTM.
            chosen = self.route_norm(seq[active])
            chosen_mask = mask[active].bool()
            compact = chosen.new_zeros(chosen.shape)
            row, col = torch.nonzero(chosen_mask, as_tuple=True)
            dest = chosen_mask.long().cumsum(dim=1)[row, col] - 1
            compact[row, dest] = chosen[row, col]
            packed = pack_padded_sequence(
                compact,
                lengths[active].to("cpu"),
                batch_first=True,
                enforce_sorted=False,
            )
            _, (hidden, _) = self.route(packed)
            features = torch.cat((hidden[-2], hidden[-1]), dim=-1)
            routes = routes.index_copy(0, active, features)
        return self.fuse(torch.cat((static, routes), dim=-1))


class TripEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.features = AttentiveFeatures(7, cfg.hidden)

    def forward(self, orders: Tensor) -> Tensor:
        # RideGym trips have no natural route history; order_seq is intentionally
        # not consumed.  Each trip remains an independent set element.
        return self.features(orders)


class GlobalEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.channels = cfg.map_channels
        self.features = AttentiveFeatures(cfg.map_channels, cfg.hidden)
        self.transformer = _transformer(cfg.hidden, cfg)

    def forward(self, global_map: Tensor) -> Tensor:
        if global_map.ndim not in (3, 4) or global_map.shape[-3] != self.channels:
            raise ValueError("global_map must have shape [C,H,W] or [B,C,H,W]")
        # Spatial coordinates are explicit input channels, so no extra cell or
        # entity positional embeddings are needed.
        single = global_map.ndim == 3
        maps = global_map.unsqueeze(0) if single else global_map
        cells = maps.flatten(2).transpose(1, 2)
        result = self.transformer(self.features(cells))
        return result.squeeze(0) if single else result


class NormalizedQK(nn.Module):
    """Unconstrained queries and squared, L2-normalized keys."""

    def __init__(self, cfg):
        super().__init__()
        self.query = nn.Sequential(
            nn.Linear(cfg.hidden, cfg.hidden), nn.GELU(), nn.Linear(cfg.hidden, cfg.qk_dim)
        )
        self.key = nn.Sequential(
            nn.Linear(cfg.hidden, cfg.hidden), nn.GELU(), nn.Linear(cfg.hidden, cfg.qk_dim)
        )

    def normalized_keys(self, trips: Tensor) -> Tensor:
        return F.normalize(self.key(trips).square(), p=2, dim=-1)

    def normalized_dummy(self, dummy: Tensor) -> Tensor:
        return self.normalized_keys(dummy)

    def forward(self, vehicles: Tensor, trips: Tensor) -> Tensor:
        return self.query(vehicles) @ self.normalized_keys(trips).transpose(0, 1)


class Critic(nn.Module):
    def __init__(self, cfg: ModelConfig, finetune):
        super().__init__()
        width = 2 * cfg.hidden
        self.transformer = _transformer(width, cfg)
        self.pool_logits = nn.Linear(width, cfg.pool_heads)
        pooled_width = width * cfg.pool_heads
        self.value = nn.Linear(pooled_width, 1)
        if finetune:
            # Keeping the linear initialization draw and isolating the larger
            # head's draws pairs all subsequent non-head initializations.
            hidden_width = pooled_width // 2
            with torch.random.fork_rng(devices=[]):
                self.value = nn.Sequential(
                    nn.Linear(pooled_width, hidden_width),
                    nn.LeakyReLU(negative_slope=0.01),
                    nn.Linear(hidden_width, 1),
                )


@dataclass
class ActorOutput:
    residual: Tensor
    n_drivers: int
    n_orders: int
    mean: Tensor
    legal: Tensor
    routes: Tensor
    indices: Tensor
    remaining: int
    fleet: Tensor
    requests: Tensor


def all_matching_tokens(output: ActorOutput, action: Tensor) -> Tensor:
    """Return CLS plus one selected pair for every vehicle.

    ``action`` uses ``-1`` for the private dummy.  The dummy row is gathered
    explicitly from the residual sequence so a map token can never be selected
    accidentally by Python's negative-indexing semantics.
    """
    n, m = output.n_drivers, output.n_orders
    if action.ndim != 1 or action.shape[0] != n:
        raise ValueError("action must have shape [N]")
    if action.dtype != torch.long:
        raise ValueError("action must be a torch.long tensor")
    action = action.to(output.residual.device)
    if torch.any((action < -1) | (action >= m)):
        raise ValueError("action entries must be -1 (dummy) or a real order")

    residual = output.residual
    cls_pair = torch.cat((residual[0], residual[n + 1]), dim=-1).unsqueeze(0)
    dummy_index = n + m + 2
    chosen_index = torch.where(
        action >= 0,
        n + 2 + action,
        torch.full_like(action, dummy_index),
    )
    vehicle = residual[1 : n + 1]
    chosen_trip = residual.index_select(0, chosen_index)
    rows = torch.cat((vehicle, chosen_trip), dim=-1)
    return torch.cat((cls_pair, rows), dim=0)


class TripleBERT(nn.Module):
    # Stage transfer deliberately excludes Actor-BERT, critic stacks and CLS.
    PRETRAIN_PREFIXES = (
        "vehicle_encoder.",
        "trip_encoder.",
        "global_encoder.",
        "qk.",
        "map_reconstruct.",
        "map_predict.",
    )

    def __init__(self, cfg: ModelConfig, *, finetune: bool, gamma=0.99, reward_scale=0.01):
        super().__init__()
        self.cfg = cfg
        self.vehicle_encoder = VehicleEncoder(cfg)
        self.trip_encoder = TripEncoder(cfg)
        self.global_encoder = GlobalEncoder(cfg)
        self.qk = NormalizedQK(cfg)
        self.dummy_trip = nn.Parameter(torch.empty(1, cfg.hidden))
        self.vehicle_cls = nn.Parameter(torch.empty(1, cfg.hidden))
        self.trip_cls = nn.Parameter(torch.empty(1, cfg.hidden))
        for token in (self.dummy_trip, self.vehicle_cls, self.trip_cls):
            nn.init.normal_(token, std=0.02)
        self.actor_bert = _transformer(cfg.hidden, cfg)
        self.critic1 = Critic(cfg, finetune)
        self.critic2 = Critic(cfg, finetune)
        self.map_reconstruct = nn.Sequential(
            nn.Linear(cfg.hidden, cfg.hidden),
            nn.GELU(),
            nn.Linear(cfg.hidden, cfg.map_channels),
        )
        self.map_predict = nn.Sequential(
            nn.Linear(cfg.hidden, cfg.hidden),
            nn.GELU(),
            nn.Linear(cfg.hidden, cfg.map_channels),
        )

        self.mean_rate = 0.0
        self.gamma = gamma
        self.scale = reward_scale
        if not finetune:
            return
        h = cfg.hidden
        self.state_tokens = nn.Parameter(torch.randn(3, h))
        self.entity_out = nn.Linear(h, h, bias=False)
        self.state_out = nn.Linear(h, h, bias=False)
        nn.init.zeros_(self.state_out.weight)
        nn.init.zeros_(self.entity_out.weight)
        levels = torch.cartesian_prod(torch.tensor(SERVICE), torch.tensor(DETOUR))
        self.register_buffer("bands", torch.cat((torch.ones(len(levels), 1), levels / 5), dim=-1))
        for name, levels in (("service", SERVICE), ("detour", DETOUR)):
            v = torch.tensor(levels)
            self.register_buffer(name, (v[:-1] + v[1:]) / 20)
        for head in (self.critic1, self.critic2):
            head.token_input = nn.Linear(9, 2 * h, bias=False)
            head.register_buffer("credit", torch.zeros(9 + 2 * h))
            head.register_buffer("center", torch.zeros(9 + 2 * h))

    def _entities(self, state: Mapping[str, Tensor]) -> Tuple[Tensor, Tensor]:
        vehicles = self.vehicle_encoder(state["drivers"], state["driver_seq"], state["driver_mask"])
        trips = self.trip_encoder(state["orders"])
        return vehicles, trips

    @staticmethod
    def _mask(logits: Tensor, legal: Tensor) -> Tensor:
        if legal.shape != (logits.shape[0], logits.shape[1] - 1):
            raise ValueError("legal must have shape [N,M]")
        return torch.cat(
            (logits[:, :-1].masked_fill(~legal.bool(), -torch.inf), logits[:, -1:]), dim=-1
        )

    def local_q(self, state: Mapping[str, Tensor]) -> Tensor:
        """Local DDQN utilities, including a learned and always-legal dummy.

        The vehicle encoder has no vehicle-to-vehicle interaction, so callers
        can slice driver rows (and the same legal rows) for local minibatches.
        No softmax is applied before a local Q regression loss.
        """
        vehicles, trips = self._entities(state)
        utilities = self.qk(vehicles, torch.cat((trips, self.dummy_trip), dim=0))
        return self._mask(utilities, state["legal"])

    def map_loss(
        self, current: Tensor, next_map: Tensor, mask_ratio: float = 0.15
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """Reconstruct the current full map and predict the next full map."""
        if not 0 <= mask_ratio <= 1:
            raise ValueError("mask_ratio must be in [0,1]")
        if current.shape != next_map.shape:
            raise ValueError("current and next maps must have the same shape")
        if current.ndim not in (3, 4):
            raise ValueError("maps must have shape [C,H,W] or [B,C,H,W]")
        height, width = current.shape[-2:]
        mask_shape = (*current.shape[:-3], 1, height, width)
        mask = torch.rand(mask_shape, device=current.device) < mask_ratio
        corrupted = torch.where(mask, torch.randn_like(current), current)
        tokens = self.global_encoder(corrupted)
        reconstruction = self.map_reconstruct(tokens).transpose(-2, -1).reshape_as(current)
        prediction = self.map_predict(tokens).transpose(-2, -1).reshape_as(current)
        reconstruction_loss = F.mse_loss(reconstruction, current)
        prediction_loss = F.mse_loss(prediction, next_map)
        return reconstruction_loss + prediction_loss, {
            "map_reconstruction_loss": reconstruction_loss,
            "map_prediction_loss": prediction_loss,
        }

    @classmethod
    def _is_pretrained_key(cls, key):
        return key == "dummy_trip" or key.startswith(cls.PRETRAIN_PREFIXES)

    def transfer_pretrained(self, source) -> None:
        """Copy the stage-one allowlist, preserving fresh actor/critic/CLS.

        ``source`` may be a model or its raw state_dict.  Full state dictionaries
        are accepted but excluded modules are never copied.  Missing allowlist
        entries and incompatible shapes fail loudly.
        """
        source = source.state_dict() if isinstance(source, nn.Module) else source
        target = self.state_dict()
        expected = [key for key in target if self._is_pretrained_key(key)]
        missing = [key for key in expected if key not in source]
        if missing:
            raise ValueError("pretraining state is missing: " + ", ".join(missing))
        for key in expected:
            if source[key].shape != target[key].shape:
                raise ValueError(f"incompatible pretraining tensor: {key}")
        with torch.no_grad():
            for key in expected:
                target[key].copy_(source[key])

        for key, param in self.named_parameters():
            if self._is_pretrained_key(key) and not key.startswith("qk."):
                param.requires_grad_(False)

    def context(self, state):
        vehicles, trips = self._entities(state)
        grid = self.global_encoder(state["global_map"])
        entities = torch.cat(
            (self.vehicle_cls, vehicles, self.trip_cls, trips, self.dummy_trip, grid)
        )
        encoded = self.actor_bert(torch.cat((entities, self.state_tokens)).unsqueeze(0))[0]
        residual = entities + self.entity_out(encoded[:-3])
        mean = self.state_out(F.normalize(encoded[-3:], dim=-1))
        n, m = len(vehicles), len(trips)
        routes = state["routes"]
        band = torch.bucketize(routes[:, :m, 0].contiguous(), self.service) * len(
            DETOUR
        ) + torch.bucketize(routes[:, :m, 1].contiguous(), self.detour)
        # Evaluate the key network once per distinct (order, state bin).
        # Multiple vehicles in the same bin share an identical key.
        indices = band * m + torch.arange(m, device=routes.device)

        return ActorOutput(
            residual,
            n,
            m,
            mean,
            state["legal"],
            routes,
            indices,
            state["remaining"],
            state["drivers"][:, 6:9],
            F.pad(state["orders"][:, 4:6], (0, 0, 0, 1)),
        )

    def _score_grid(self, out, z):
        """Score each conditional key and the shared representation of private idle."""
        n, m = out.n_drivers, out.n_orders
        vehicles = out.residual[1 : n + 1]
        trips = out.residual[n + 2 : n + 2 + m]
        dummy = out.residual[n + 2 + m : n + 3 + m]
        q = self.qk.query(vehicles)
        dummy_score = q @ self.qk.normalized_dummy(dummy).T
        tokens = trips[None] + (self.bands @ z)[:, None]
        keys = self.qk.normalized_keys(tokens.flatten(0, 1))
        return q @ keys.T, dummy_score

    def scores(self, out, z):
        if not torch.is_grad_enabled() and not torch.count_nonzero(z):
            n, m = out.n_drivers, out.n_orders
            vehicles = out.residual[1 : n + 1]
            trips_with_idle = out.residual[n + 2 : n + 3 + m]
            return self._mask(self.qk(vehicles, trips_with_idle), out.legal)
        full, dummy_score = self._score_grid(out, z)
        real = full.gather(1, out.indices)
        return self._mask(torch.cat((real, dummy_score), dim=1), out.legal)

    def deployment_scores(self, out):
        return self.scores(out, out.mean)

    def tokens(self, out, action):
        pairs = all_matching_tokens(out, action)
        real = (action >= 0).float().unsqueeze(1)
        route = out.routes[torch.arange(len(action), device=action.device), action]
        x = torch.cat(
            (real, route, out.fleet, real * out.fleet[:, :1], out.requests[action]), dim=1
        )
        for head in (self.critic1, self.critic2):
            inputs = pairs + F.pad(head.token_input(x), (0, 0, 1, 0))
            hidden = head.transformer(inputs.unsqueeze(0))[0]
            # Concatenate observed pair attributes and contextualized token features.
            features = torch.cat((x, 0.1 * hidden[1:]), dim=1)
            yield head, hidden, features

    def q_values(self, output, action):
        duration = (
            output.remaining
            if self.gamma == 1
            else (1 - self.gamma**output.remaining) / (1 - self.gamma)
        )
        base = self.mean_rate * duration
        values = []
        for head, hidden, features in self.tokens(output, action):
            pooled = head.pool_logits(hidden).softmax(0).T @ hidden
            global_q = head.value(pooled.flatten()).squeeze()
            credit = (features - head.center).sum(0) @ head.credit
            values.append(base + global_q + self.scale * credit)
        return tuple(values)
