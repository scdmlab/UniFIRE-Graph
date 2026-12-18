"""Offline checks for the paired TS-SatFire temporal ablation."""
import unittest
from types import SimpleNamespace

import torch
from graph_v2 import GraphV2
from launch_windows import HERE, LENGTHS, OUT, read
from unified_worker import colab_definitions
from window_worker import HistoryV2, recent


class HistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(515)
        cls.frames = torch.randn(20, 8, 32, 32) - 2
        cls.terrain = torch.randn(2, 3, 32, 32)
        cls.cache = SimpleNamespace(frame_ids=torch.arange(20).view(2, 10), rows=[0, 1])

    def test_reference_and_initialization(self):
        for arm in ("plain", "graph"):
            torch.manual_seed(42)
            reference = GraphV2("v2_" + arm)
            x = self.frames[self.cache.frame_ids]
            for days in (*LENGTHS, 10):
                torch.manual_seed(42)
                net = HistoryV2(days, arm)
                for k, v in reference.state_dict().items():
                    self.assertTrue(torch.equal(net.state_dict()[k], v))
                if days == 10:
                    self.assertTrue(torch.equal(reference(x, self.terrain), net(x, self.terrain)))
                z = net(x[:, -days:], self.terrain)
                self.assertEqual(z.shape, (2, 7, 32, 32))
                z.square().mean().backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in net.parameters()))
                self.assertEqual(net.stem[0][0].weight.grad[:, :8*(10-days)].count_nonzero(), 0)

    def test_observations_and_statistics(self):
        for days in LENGTHS:
            view = recent(self.cache, days)
            self.assertEqual(self.cache.frame_ids.shape, (2, 10))
            x = self.frames[view.frame_ids]
            self.assertTrue(torch.equal(x, self.frames[self.cache.frame_ids][:, -days:]))
            altered = self.frames.clone()
            altered[self.cache.frame_ids[:, :-days]] = float("nan")
            self.assertTrue(torch.equal(x, altered[view.frame_ids]))
            net = HistoryV2(days, "graph")
            seen = []
            for layer in (net.stem, net.af, net.front_features):
                layer.register_forward_pre_hook(lambda m, args: seen.append(args[0]))
            net(x, self.terrain)
            stack, terrain, peak, mean = seen[0].split([80, 3, 8, 8], dim=1)
            self.assertTrue(torch.equal(terrain, self.terrain))
            self.assertTrue(torch.equal(stack[:, -8*days:], x.flatten(1, 2)))
            self.assertEqual(stack[:, :8*(10-days)].count_nonzero(), 0)
            self.assertTrue(torch.equal(peak, x.amax(1)))
            self.assertTrue(torch.equal(mean, x.mean(1)))
            for h in seen[1:]:
                self.assertTrue(torch.equal(h[:, -8:], x[:, -1] - mean))

    def test_batch_membership(self):
        c = colab_definitions(HERE.parent / "colab/unified_wildfire_a100.ipynb")
        manifest = read(OUT.parent / "nrp_unified_wildfire_v1/input/manifest.json")
        for split in ("train", "val", "test"):
            rows = c["Windows"](None, manifest[split]).rows
            self.assertTrue(all(i >= 9 for _, i in rows))
            cache = SimpleNamespace(rows=rows, frame_ids=torch.stack(
                [torch.arange(i - 9, i + 1) for _, i in rows]))
            for days in LENGTHS:
                view = recent(cache, days)
                self.assertIs(view.rows, rows)
                self.assertEqual(view.frame_ids.tolist(),
                                 [list(range(i - days + 1, i + 1)) for _, i in rows])


if __name__ == "__main__":
    unittest.main()
