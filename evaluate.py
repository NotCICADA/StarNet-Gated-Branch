"""Validation and BN refresh. Each view starts from the original checkpoint."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from models import load
from training.input import sets


@torch.no_grad()
def refresh(net, train, view, bf16):
    """Use label-free, ordered training samples. Only the BN buffers may change."""
    net.eval()
    dev = train.data.device
    perm = torch.randperm(len(train.data), generator=torch.Generator().manual_seed(2026))
    gen = torch.Generator(device=dev).manual_seed(int(view) if view != "raw" else 0)
    layers = [m for m in net.modules() if isinstance(m, nn.BatchNorm2d)]
    momenta = [m.momentum for m in layers]
    for bn in layers:
        bn.reset_running_stats()
        bn.train()
    n = 0
    try:
        for idx in perm.to(dev).split(128):
            if view == "raw":
                x = train.data[idx, 4:-4, 4:-4]
            else:
                off = torch.randint(9, (2,len(idx),1), device=dev, generator=gen)
                flip = torch.rand(len(idx),1,device=dev,generator=gen) < .5
                y = off[0] + train.axis
                col = off[1] + torch.where(flip,31-train.axis,train.axis)
                x = train.data[idx[:,None,None],y[:,:,None],col[:,None,:]]
            n += len(idx)
            for bn in layers:
                bn.momentum = len(idx)/n
            x = ((x.float()/255 - train.mean)/train.std).permute(0,3,1,2)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
                z = net(x)
            if not z.isfinite().all():
                raise ArithmeticError("Non-finite scores during BN refresh")
    finally:
        for bn, old in zip(layers, momenta):
            bn.momentum = old
        net.eval()
    assert n == len(train.data)


@torch.inference_mode()
def score(net, val, bf16):
    dev = val.data.device
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
        logits = torch.cat([net(x).float() for x,_ in val.batches(128)])
    if not logits.isfinite().all():
        raise ArithmeticError("Non-finite validation scores")
    correct = int((logits.argmax(1) == val.labels).sum())
    return dict(n=len(logits), correct=correct, top1_pct=100*correct/len(logits))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--data", default="data")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--variant", choices=["full","D","early","late", *(f"no_{i}" for i in range(1,6))], default="full")
    parser.add_argument("--bn", choices=["native","raw","2026","2027","2028","2029","new3"], default="native")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    bf16 = torch.device(args.device).type=="cuda" and torch.cuda.is_bf16_supported()
    views = ["2027","2028","2029"] if args.bn == "new3" else [args.bn]
    records = []
    for view in views:
        net, cp = load(args.checkpoint, args.device, args.variant)
        cfg = cp["config"]
        if not records:
            train, val = sets(cfg["classes"], args.data, args.device, small=cfg["smoke"])
        if view != "native":
            refresh(net, train, view, bf16)
        records.append(dict(view=view, **score(net, val, bf16)))
    result = dict(config=cfg, variant=args.variant, epoch=cp["epoch"],
                  precision="BF16" if bf16 else "FP32", views=records,
                  mean_pct=sum(r["top1_pct"] for r in records)/len(records))
    print(json.dumps(result))
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open("x") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
