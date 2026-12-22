"""KFPO policy networks (pretrain scorer + finetune scale head)."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """Plain MLP: ``act`` between hidden layers, no activation on the output."""

    def __init__(self, layer_sizes, dropout: float = 0.0, bias: bool = True):
        super().__init__()
        if len(layer_sizes) < 2:
            raise ValueError("MLP needs at least an input and an output size")
        self.layer_sizes = list(layer_sizes)
        self.act = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            nn.Linear(self.layer_sizes[i], self.layer_sizes[i + 1], bias=bias)
            for i in range(len(self.layer_sizes) - 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers[:-1]:
            x = self.dropout(self.act(layer(x)))
        return self.layers[-1](x)


class SelfAttention(nn.Module):
    """Additive self-attention producing ``r`` attention maps over the sequence."""

    def __init__(self, input_dim: int, da: int, r: int):
        super().__init__()
        self.ws1 = nn.Linear(input_dim, da, bias=False)
        self.ws2 = nn.Linear(da, r, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        attn_mat = F.softmax(self.ws2(torch.tanh(self.ws1(h))), dim=1)
        return attn_mat.permute(0, 2, 1)


class Sequence_Classifier(nn.Module):
    """Attention-pool a variable-length feature block down to ``class_num`` values."""

    def __init__(self, class_num: int = 1, hs: int = 128, da: int = 128, r: int = 4):
        super().__init__()
        self.attention = SelfAttention(hs, da, r)
        self.classifier = MLP([hs * r, (hs * r + class_num) // 2, class_num])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_mat = self.attention(x)
        m = torch.bmm(attn_mat, x)
        return self.classifier(m.reshape(m.size(0), -1))


class PairScorer(nn.Module):
    """Stage-1 network: pairwise (vehicle, order) scorer."""

    def __init__(
        self,
        state_dim: int,
        order_dim: int,
        hidden: int = 128,
        extra_pair_dim: int = 0,
    ):
        super().__init__()
        self.state_dim = int(state_dim)
        self.order_dim = int(order_dim)
        self.hidden = int(hidden)
        self.extra_pair_dim = int(extra_pair_dim)
        self.mlp = MLP(
            [self.state_dim + self.order_dim + self.extra_pair_dim, self.hidden, self.hidden]
        )
        self.actor = MLP([self.hidden, 1])
        # Scores the idle action from the vehicle features alone: there is no
        # order to pair with, so it cannot go through the pair path.
        self.idle_head = MLP([self.state_dim, self.hidden, 1])

        for head in (self.actor, self.idle_head):
            nn.init.zeros_(head.layers[-1].weight)
            nn.init.zeros_(head.layers[-1].bias)
        self.relu = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        self.softmax = nn.Softmax(dim=-1)

    def features(
        self,
        order: torch.Tensor,
        x_state: torch.Tensor,
        x_order: torch.Tensor,
        pair_extra: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return the flat ``(n_pairs, hidden)`` feature block for every pair."""

        if x_order.shape[-1] > 0:
            worker = torch.cat([x_state, x_order], dim=-1)
        else:
            worker = x_state
        n_vehicles = worker.shape[0]
        n_orders = order.shape[0]
        if n_orders == 0 or n_vehicles == 0:
            return worker.new_zeros((0, self.hidden))

        worker_expanded = worker.unsqueeze(1).expand(-1, n_orders, -1)
        order_expanded = order.unsqueeze(0).expand(n_vehicles, -1, -1)
        parts = [worker_expanded, order_expanded]
        if self.extra_pair_dim > 0:
            if pair_extra is None:
                raise ValueError(
                    "this PairScorer was built with extra_pair_dim=%d, so "
                    "pair_extra is required" % self.extra_pair_dim
                )
            if pair_extra.shape != (n_vehicles, n_orders, self.extra_pair_dim):
                raise ValueError(
                    "pair_extra must be (%d, %d, %d); got %s"
                    % (n_vehicles, n_orders, self.extra_pair_dim, tuple(pair_extra.shape))
                )
            parts.append(pair_extra.to(worker_expanded.dtype))
        combined = torch.cat(parts, dim=2)
        return self.mlp(combined.reshape(-1, combined.shape[-1]))

    def logits(
        self,
        order: torch.Tensor,
        x_state: torch.Tensor,
        x_order: torch.Tensor,
        n_dummy: int = 0,
        pair_extra: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Raw ``(n_vehicles, n_orders + n_dummy)`` logits, softmax NOT applied."""

        n_vehicles = x_state.shape[0]
        n_orders = order.shape[0]
        if n_vehicles == 0:
            return x_state.new_zeros((0, n_orders + n_dummy))

        feature = self.features(order, x_state, x_order, pair_extra)
        if feature.shape[0] > 0:
            q_vector = self.actor(self.relu(feature))
            q_matrix = q_vector.view(n_vehicles, n_orders)
        else:
            q_matrix = x_state.new_zeros((n_vehicles, 0))

        if n_dummy <= 0:
            return q_matrix
        idle = self.idle_head(x_state).view(n_vehicles, -1)
        if idle.shape[1] > n_dummy:
            idle = idle[:, :n_dummy]
        elif idle.shape[1] < n_dummy:
            pad = x_state.new_zeros((n_vehicles, n_dummy - idle.shape[1]))
            idle = torch.cat([idle, pad], dim=1)
        return torch.cat([q_matrix, idle], dim=1)

    def forward(
        self,
        order: torch.Tensor,
        x_state: torch.Tensor,
        x_order: torch.Tensor,
        n_dummy: int = 0,
        pair_extra: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logits = self.logits(order, x_state, x_order, n_dummy, pair_extra)
        return self.softmax(logits) + 1e-8


class PairScorerTuned(PairScorer):
    """Stage-2 network: frozen stage-1 scorer plus a fleet-wide scale head."""

    def __init__(
        self,
        state_dim: int,
        order_dim: int,
        hidden: int = 128,
        ctrl_r: int = 4,
        a_t_activation: str = "softplus",
        extra_pair_dim: int = 0,
    ):
        super().__init__(state_dim, order_dim, hidden, extra_pair_dim)
        self.controller = Sequence_Classifier(1, self.hidden, self.hidden, ctrl_r)
        if a_t_activation not in ("softplus", "tanh_plus_1"):
            raise ValueError(
                "a_t_activation must be 'softplus' or 'tanh_plus_1'; got %r" % (a_t_activation,)
            )
        self.a_t_activation = a_t_activation
        self.softplus = nn.Softplus()
        self.tanh = nn.Tanh()
        import math

        last = self.controller.classifier.layers[-1]
        nn.init.zeros_(last.weight)
        with torch.no_grad():
            if a_t_activation == "tanh_plus_1":
                last.bias.fill_(0.0)
            else:
                last.bias.fill_(math.log(math.expm1(1.0)))

    def scale_value(self, feature: torch.Tensor) -> torch.Tensor:
        """The scalar ``a_t``, from the detached pair-feature block."""

        out = self.controller(feature)
        if self.a_t_activation == "tanh_plus_1":
            return self.tanh(out) + 1.0
        return self.softplus(out)

    def forward(
        self,
        order: torch.Tensor,
        x_state: torch.Tensor,
        x_order: torch.Tensor,
        n_dummy: int = 0,
        pair_extra: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logits = self.rescaled_logits(order, x_state, x_order, n_dummy, pair_extra)
        return self.softmax(logits) + 1e-8

    def rescaled_logits(
        self,
        order: torch.Tensor,
        x_state: torch.Tensor,
        x_order: torch.Tensor,
        n_dummy: int = 0,
        pair_extra: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Scorer logits multiplied by the learned fleet-wide scale."""

        logits = super().logits(order, x_state, x_order, n_dummy, pair_extra)
        n_vehicles = x_state.shape[0]
        order.shape[0]
        feature = self.features(order, x_state, x_order, pair_extra)
        if feature.shape[0] == 0 or n_vehicles == 0:
            return logits

        # Detach the features: stage 2 must not move the stage-1 weights, only
        # the scale that multiplies their scores.
        feature = feature.detach().reshape(1, -1, self.hidden)
        return logits.detach() * self.scale_value(feature)
