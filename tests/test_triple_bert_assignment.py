"""Regressions for Assignment-Net transfer and route-conditioned deployment."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace


@unittest.skipUnless(find_spec("torch") and find_spec("scipy"), "Requires benchmark dependencies")
class AssignmentTransferTests(unittest.TestCase):
    def test_local_scores_and_checkpoint_roundtrip(self):
        import torch

        from benchmark.config import BenchmarkConfig
        from iddqn.assignment_net import AssignmentNet
        from triple_bert.assignment import AssignmentInputs, AssignmentTripleBERT
        from triple_bert.dispatch import load_dispatch
        from triple_bert.learner import TrainConfig
        from triple_bert.model import ModelConfig
        from triple_bert.train import save

        cfg = ModelConfig(hidden=16, layers=1, qk_dim=16)
        local = AssignmentNet(10, 7, 7, embed_dim=16, tf_heads=4).eval()
        source = {"net_arch": "assignment", "online": local.state_dict()}
        model = AssignmentTripleBERT(cfg, assignment=source).eval()
        bm = BenchmarkConfig(network_kind="manhattan")
        features = AssignmentInputs(bm, cfg, bm.area, None, None).to_dict()
        state = {
            "drivers": torch.randn(3, 10),
            "driver_seq": torch.randn(3, 6, 7),
            "driver_mask": torch.ones(3, 6),
            "orders": torch.randn(2, 7),
            "legal": torch.ones(3, 2, dtype=torch.bool),
        }
        with torch.no_grad():
            real, idle = local.q_matrix(
                state["drivers"], state["driver_seq"], state["driver_mask"], state["orders"]
            )
            expected = torch.cat((real, idle[:, None]), dim=1)
            torch.testing.assert_close(model.local_q(state), expected)
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "triple_bert_final.pt"
                learner = SimpleNamespace(model=model, cfg=TrainConfig())
                save(path, learner, features, "finetune", 12)
                restored = load_dispatch(path, "cpu")(bm)
            self.assertIsInstance(restored.model, AssignmentTripleBERT)
            torch.testing.assert_close(restored.model.local_q(state), expected)

    def test_service_and_detour_interpolation(self):
        import torch

        from triple_bert.assignment import interpolate_keys

        # Distinct scores make the order of the 3 x 2 grid observable.
        grid = torch.arange(6.0).expand(1, 4, 6)
        routes = torch.tensor([[[-0.1, 0.0], [0.2, 0.3], [0.8, 0.0], [1.5, 0.7]]])
        expected = torch.tensor([[0.0, 1.5, 3.0, 5.0]])
        torch.testing.assert_close(interpolate_keys(grid, routes), expected)
