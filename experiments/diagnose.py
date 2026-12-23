"""Replay the plain triple product and count the first monitored failure per image."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from models import load
from training.input import sets


@torch.inference_mode()
def trace(net, val, bf16):
    first, peaks = {}, {}
    pos = 0

    def observe(name, x):
        flat = x.flatten(1)
        finite = torch.isfinite(flat)
        peaks[name] = max(peaks.get(name,0.), float(torch.where(finite,flat.abs(),0.).amax()))
        for k in (~finite.all(1)).nonzero().flatten().tolist():
            first.setdefault(int(val.ids[pos+k]),name)
        return x

    bad = 0
    with torch.autocast(val.data.device.type, dtype=torch.bfloat16, enabled=bf16):
        for x,_ in val.batches(128):
            j = 0
            v = observe("stem",net.stem(x))
            for i, stage in enumerate(net.stages):
                v = observe(f"stage{i+1}",stage[0](v))
                for b in list(stage)[1:]:
                    j += 1
                    name = f"B{j}."
                    h = observe(name+"spatial",b.spatial(v))
                    a = observe(name+"a",b.activate(b.branch1(h)))
                    q = observe(name+"b",b.branch2(h))
                    ab = observe(name+"ab",a*q)
                    c = observe(name+"c",b.branch3(h))
                    abc = observe(name+"abc",ab*c)
                    z = observe(name+"project.conv",b.project[0](abc))
                    z = observe(name+"project.bn",b.project[1](z))
                    v = observe(name+"res",v+observe(name+"out",b.spatial_out(z)))
            v = observe("norm",net.norm(v))
            v = observe("pool",net.pool(v))
            scores = observe("head",net.head(v.flatten(1)))
            torch.testing.assert_close(scores,net(x),rtol=0,atol=0,equal_nan=True)
            bad += int((~scores.isfinite().all(1)).sum())
            pos += len(x)
    return dict(nonfinite_logits_images=bad, n=pos, first=dict(Counter(first.values())),
                first_by_id=first, finite_peak=peaks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--data",default="data")
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    net, cp = load(a.checkpoint,a.device)
    cfg = cp["config"]
    if cfg["arm"] != "A":
        p.error("This replay requires A")
    _, val = sets(cfg["classes"],a.data,a.device,small=cfg["smoke"])
    modes = [False,True] if val.data.is_cuda and torch.cuda.is_bf16_supported() else [False]
    result = dict(epoch=cp["epoch"],config=cfg)
    for mode in modes:
        result["BF16" if mode else "FP32"] = trace(net,val,mode)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x") as f:
        json.dump(result,f,indent=2)
