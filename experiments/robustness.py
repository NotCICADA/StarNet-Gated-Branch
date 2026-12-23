"""All twelve CIFAR-10 conditions plus clean. CPU FP32, same draws across arms."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from models import load
from training.input import dataset
from .gaussian import blur, make_kernel

LEVELS = {"clean":[0], "noise":[.05,.1,.15,.2], "side_px":[8,12,16,20], "blur":[.5,1.,1.5,2.]}
MEAN = np.array([.4914,.4822,.4465], np.float32)
STD = np.array([.2470,.2435,.2616], np.float32)


def perturb(x, kind, level, rng):
    if kind == "noise":
        x += np.float32(level)*rng.standard_normal(x.shape, dtype=np.float32)
        np.clip(x,0,1,out=x)
    elif kind == "side_px":
        for im, (r,c) in zip(x, np.floor(rng.random((len(x),2))*(33-level)).astype(int)):
            im[r:r+level,c:c+level] = MEAN
    elif kind == "blur":
        x = blur(x, make_kernel(level))
    return x


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--data", default="data")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    net, cp = load(a.checkpoint)
    cfg = cp["config"]
    if cfg["classes"] != 10 or cfg["arm"] not in ("M","G","W"):
        p.error("Expected CIFAR-10 M/G/W")
    if not cfg["smoke"] and (cp["epoch"] != 200 or (cfg["arm"]=="G" and not cfg["matched"])):
        p.error("Use the last checkpoint of matched G, M or original W.")
    x, y, _, ids = dataset(10, a.data)
    if cfg["smoke"]:
        ids = ids[:32]
    x, y = x[ids].numpy(), y[ids]
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm","seed","epoch","smoke","kind","level","n","correct","pct"])
        for kind, levels in LEVELS.items():
            for level in levels:
                rng = np.random.Generator(np.random.PCG64(20261224 if kind=="side_px" else 20261223))
                correct = 0
                for i in range(0,len(x),16):
                    rgb = perturb(x[i:i+16].astype(np.float32)/np.float32(255),kind,level,rng)
                    z = net(torch.from_numpy((rgb-MEAN)/STD).permute(0,3,1,2))
                    assert torch.isfinite(z).all()
                    correct += int((z.argmax(1)==y[i:i+16]).sum())
                w.writerow([cfg["arm"],cfg["seed"],cp["epoch"],cfg["smoke"],kind,level,len(y),
                            correct,100*correct/len(y)])


if __name__ == "__main__":
    main()
