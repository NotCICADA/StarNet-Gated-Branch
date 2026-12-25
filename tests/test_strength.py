import tempfile
from pathlib import Path
import unittest
import torch
from models import build, load, prune, gated_triple


class GateTest(unittest.TestCase):
    def test_strength(self):
        torch.set_num_threads(1)
        x = torch.randn(2, 3, 32, 32)
        g = build("G", 42, matched=True).eval()
        net = build("L", 42, matched=True).eval()
        self.assertEqual(sum(p.numel() for p in net.parameters()), 2127695)
        self.assertTrue(torch.equal(net(x), g(x)))
        net(x).sum().backward()
        for i, b in enumerate(gated_triple.blocks(net)):
            self.assertTrue(torch.isfinite(b.theta.grad).item())
            self.assertNotEqual(b.theta.grad.item(), 0.)
            with torch.no_grad():
                b.theta.fill_(i + 1.)
        self.assertTrue(torch.equal(prune(g)(x), prune(net)(x)))
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "model.pt"
            torch.save(dict(config=dict(arm="L", seed=42, matched=True, classes=10),
                            model=net.state_dict()), f)
            for name, indices, n in [("full", range(1,6), 2127695),
                                     ("no_1", range(2,6), 2123470),
                                     ("no_5", range(1,5), 1864526), ("D", (), 1711562)]:
                m, _ = load(f, variant=name)
                self.assertEqual(sum(p.numel() for p in m.parameters()), n)
                ref = prune(net, keep=indices).to(memory_format=torch.channels_last)
                torch.testing.assert_close(m(x), ref(x))
