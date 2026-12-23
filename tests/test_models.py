import csv
from pathlib import Path
import unittest
import torch
from models import build, paired, prune, gated_triple


class Architectures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_counts_and_forward(self):
        with Path("results/data/architecture.csv").open() as f:
            for row in csv.DictReader(f):
                with self.subTest(row["model"]):
                    net = build(row["model"], 42).eval()
                    self.assertEqual(sum(p.numel() for p in net.parameters()),int(row["params"]))
                    macs = []
                    def measure(m, args, out):
                        if isinstance(m,torch.nn.Linear):
                            macs.append(out.numel()*m.in_features)
                        else:
                            macs.append(out.numel()*m.weight[0].numel())
                    for m in net.modules():
                        if isinstance(m,(torch.nn.Conv1d,torch.nn.Conv2d,torch.nn.Linear)):
                            m.register_forward_hook(measure)
                    logits = net(torch.randn(1,3,32,32))
                    self.assertEqual(tuple(logits.shape),(1,10))
                    self.assertTrue(logits.isfinite().all())
                    self.assertEqual(sum(macs), int(row["mac"]))

    def test_matched_and_deletion(self):
        for classes in (10,100):
            for seed in (42,43,44):
                m = build("M", seed, classes, True)
                g = build("G", seed, classes, True)
                self.assertTrue(all(torch.equal(v,m.state_dict()[k]) for k,v in paired.common(g).items()))
                d = prune(g)
                self.assertEqual(sum(p.numel() for p in m.parameters()),sum(p.numel() for p in d.parameters()))
                self.assertFalse(any("branch3" in k for k in d.state_dict()))
                x = torch.randn(2,3,32,32)
                for b in gated_triple.blocks(g):
                    v = b.gate(torch.linspace(-50,50,101))
                    self.assertTrue(((v>=.5)&(v<=1.5)).all())
                    b.alpha = 0.
                self.assertTrue(torch.equal(g.eval()(x),d(x)))
                self.assertTrue(torch.equal(m.eval()(x),d(x)))

    def test_zero_init_and_gradients(self):
        m = build("M", 42)
        z = build("Z", 42)
        x = torch.randn(4,3,32,32)
        y = z(x)
        self.assertTrue(torch.equal(m(x),y))
        y.square().sum().backward()
        for b in gated_triple.blocks(z):
            grad = b.branch3.weight.grad
            self.assertTrue(grad.isfinite().all() and grad.abs().sum()>0)

    def test_other_controls(self):
        for arm in ("S4-8","S4-32","P"):
            self.assertEqual(tuple(build(arm,42).eval()(torch.randn(2,3,32,32)).shape),(2,10))
        for arm in ("A","W"):
            self.assertEqual(build(arm,42,100).head.out_features,100)


if __name__ == "__main__":
    unittest.main()
