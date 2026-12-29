"""Fine-tune from Assignment-Net local utilities and a pretrained Triple-BERT map."""

import torch
from torch import nn

from iddqn.assignment_net import AssignmentNet
from iddqn.features import FeatureConfig, FeatureEncoder

from .features import Encoder
from .model import DETOUR, SERVICE, TripleBERT


class AssignmentInputs(Encoder):
    """Keep the local model's six en-route orders and the map's saved scales."""

    sequence_schema = "assignment_orders_6"

    def __init__(self, bm, model_cfg, area, network, feature_config):
        super().__init__(bm, model_cfg, area, network, feature_config)
        self.local = FeatureEncoder(
            FeatureConfig(
                area=self.area,
                max_capacity=self._cfg["max_capacity"],
                max_wait=self._cfg["max_wait"],
                horizon=self._cfg["horizon"],
                max_seq_len=6,
            )
        )

    def _driver_inputs(self, observations, time, env):
        _, drivers, sequences, masks = self.local.encode_drivers_struct(observations, time)
        return drivers, sequences, masks


class AssignmentKeys(nn.Module):
    """Assignment-Net squares and sum-normalizes its keys, with a direct idle key."""

    def __init__(self, net):
        super().__init__()
        self.query = net.driver_mul
        self.key = net.order_mul

    @staticmethod
    def normalized_dummy(values):
        weights = values.square()
        return weights / weights.sum(-1, keepdim=True).clamp_min(1e-6)

    def normalized_keys(self, trips):
        return self.normalized_dummy(self.key(trips))

    def forward(self, vehicles, trips_with_idle):
        query = self.query(vehicles)
        real = self.normalized_keys(trips_with_idle[:-1])
        idle = self.normalized_dummy(trips_with_idle[-1:])
        return torch.cat((query @ real.T, query @ idle.T), dim=1)


def interpolate_keys(scores, routes):
    """Interpolate in the service × detour grid. Routes are in tens of minutes."""
    service = scores.new_tensor(SERVICE) / 10
    detour = scores.new_tensor(DETOUR) / 10
    x = routes[..., 0].contiguous().clamp(service[0], service[-1])
    y = routes[..., 1].contiguous().clamp(detour[0], detour[-1])
    lo = torch.bucketize(x, service[1:-1].contiguous())
    fraction = (x - service[lo]) / (service[lo + 1] - service[lo])
    detour_fraction = (y - detour[0]) / (detour[1] - detour[0])

    def at_detour(column):
        index = (lo * len(DETOUR) + column).unsqueeze(-1)
        lower = scores.gather(2, index).squeeze(-1)
        upper = scores.gather(2, index + len(DETOUR)).squeeze(-1)
        return torch.lerp(lower, upper, fraction)

    return torch.lerp(at_detour(0), at_detour(1), detour_fraction)


class AssignmentTripleBERT(TripleBERT):
    """Use discrete keys for policy updates and half-scale interpolation at deployment."""

    def __init__(self, cfg, *, assignment=None, gamma=0.99, reward_scale=0.01):
        super().__init__(cfg, finetune=True, gamma=gamma, reward_scale=reward_scale)
        # Match the public IDDQN assignment architecture, including attention heads.
        net = AssignmentNet(10, 7, 7, embed_dim=cfg.hidden, tf_heads=4)
        if assignment is not None:
            if assignment.get("net_arch") != "assignment":
                raise ValueError("Expected an IDDQN Assignment-Net checkpoint")
            net.load_state_dict(assignment["online"])
        self.vehicle_encoder = net.driver_enc.requires_grad_(False)
        self.trip_encoder = net.order_enc.requires_grad_(False)
        self.qk = AssignmentKeys(net)
        self.dummy_trip = nn.Parameter(net.dummy_embed.detach()[None], requires_grad=False)

    def transfer_map(self, state):
        for name in ("global_encoder", "map_reconstruct", "map_predict"):
            prefix = name + "."
            module = getattr(self, name)
            module.load_state_dict(
                {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
            )
            module.requires_grad_(False)

    def deployment_scores(self, out):
        scores, idle = self._score_grid(out, 0.5 * out.mean)
        if not out.n_orders:
            return idle
        grid = scores.view(out.n_drivers, len(self.bands), out.n_orders).transpose(1, 2)
        real = interpolate_keys(grid, out.routes[:, :out.n_orders])
        return self._mask(torch.cat((real, idle), dim=1), out.legal)
