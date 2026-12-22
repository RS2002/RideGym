"""Optional distance and ordinal rank features for the pair scorer."""

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from iddqn.features import Coord
from iddqn.features import FeatureConfig as BaseConfig
from iddqn.features import FeatureEncoder as BaseEncoder


@dataclass
class FeatureConfig(BaseConfig):
    coord_to_km: Tuple[float, float] = (1.0, 1.0)


class FeatureEncoder(BaseEncoder):
    def scene_scale_km(self) -> float:
        """Diagonal of the service area in kilometres -- the scene's length unit."""

        kx, ky = self.cfg.coord_to_km
        return float(np.hypot(self._xspan * kx, self._yspan * ky))

    def encode_pair_extra(
        self,
        driver_locations: List[Coord],
        order_origins: List[Coord],
    ) -> np.ndarray:
        """Per-(driver, order) pickup-distance columns, shape ``[N, M, 2]``."""

        n, m = len(driver_locations), len(order_origins)
        if n == 0 or m == 0:
            return np.zeros((n, m, 2), dtype=np.float32)

        kx, ky = self.cfg.coord_to_km
        locs = np.asarray(driver_locations, dtype=np.float64)  # [N, 2]
        origins = np.asarray(order_origins, dtype=np.float64)  # [M, 2]
        diff = locs[:, None, :] - origins[None, :, :]  # [N, M, 2]
        diff[:, :, 0] *= kx
        diff[:, :, 1] *= ky
        dist_km = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))  # [N, M]

        scale = max(self.scene_scale_km(), 1e-9)
        norm = dist_km / scale

        order_in_row = np.argsort(np.argsort(dist_km, axis=1), axis=1)
        rank = order_in_row.astype(np.float64) / max(m - 1, 1)

        return np.stack([norm, rank], axis=2).astype(np.float32)


def make_encoder(cfg, network):
    graph = cfg.network_kind in ("osmnx", "nyc")
    area = network.bounds if graph else cfg.area
    latitude = (area[1] + area[3]) / 2
    scale = (111.0 * np.cos(np.radians(latitude)), 111.0) if graph else (1.0, 1.0)
    return FeatureEncoder(
        FeatureConfig(
            area=area,
            max_capacity=cfg.driver_capacity,
            horizon=cfg.horizon,
            max_wait=cfg.order_timeout or cfg.horizon,
            coord_to_km=scale,
        )
    )
