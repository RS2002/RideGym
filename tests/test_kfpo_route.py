"""Protect K indexing and the distinction between sampling and matching."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace


@unittest.skipUnless(find_spec("torch") and find_spec("scipy"), "Requires benchmark dependencies")
class RouteTests(unittest.TestCase):
    def test_returns_include_today_and_at_most_k_future_steps(self):
        import torch

        from kfpo.route import targets

        rewards = torch.tensor([[1.0, 2.0], [2.0, 6.0], [4.0, 8.0]])
        steps = [SimpleNamespace(rewards=row) for row in rewards]
        torch.testing.assert_close(targets(steps, 0), rewards)
        one = torch.tensor([[2.0, 5.0], [4.0, 10.0], [4.0, 8.0]])
        torch.testing.assert_close(targets(steps, 1, 0.5), one)
        full = torch.tensor([[3.0, 7.0], [4.0, 10.0], [4.0, 8.0]])
        torch.testing.assert_close(targets(steps, 30, 0.5), full)

    def test_checkpoint_preserves_sampling_and_collision_resolution(self):
        import torch

        from benchmark.config import BenchmarkConfig
        from benchmark.evaluate import load_rl_dispatch
        from benchmark.runner import run_episode
        from kfpo.route import RoutePolicy

        cfg = BenchmarkConfig(network_kind="manhattan", num_drivers=20, horizon=4, num_orders=6)
        # With uniform logits many drivers propose the same real order.
        blob = dict(mode="sample", weights=RoutePolicy().state_dict(), seed=1, deploy_temperature=0.2)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "kfpo_route_final.pt"
            torch.save(blob, path)
            factory = load_rl_dispatch("", str(path), method="kfpo")
        actor = factory(cfg)
        self.assertEqual(actor.mode, "sample")
        self.assertEqual(actor.temp, 0.2)
        first, _ = run_episode(actor, "sample", cfg, verbose=False)
        counts = actor.counts.copy()
        self.assertGreater(counts["collisions"], 0)
        self.assertEqual(counts["proposals"], counts["collisions"] + first["confirmed"])
        second, _ = run_episode(actor, "sample", cfg, verbose=False)
        self.assertEqual(counts, actor.counts)
        self.assertEqual(first["total_reward"], second["total_reward"])
