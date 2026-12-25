"""Train one predeclared arm. All checkpoints use the public release schema."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from models import ARMS, build, gated_triple, prune
from training.input import sets
from training.engine import epoch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--seed", type=int, choices=[42,43,44], default=42)
    p.add_argument("--classes", type=int, choices=[10,100], default=10)
    p.add_argument("--matched", action="store_true")
    p.add_argument("--data", default="data")
    p.add_argument("--download", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--smoke", action="store_true", help="32 train + 32 validation images, one step")
    p.add_argument("--snapshots", action="store_true", help="Keep nine intermediate evaluation states")
    a = p.parse_args()
    torch.set_num_threads(1)
    device = torch.device(a.device)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if not a.smoke and (not bf16 or torch.cuda.get_device_capability(device)[0] < 8):
        p.error("Formal runs require native CUDA BF16. For small CPU checks use --smoke.")
    matched = a.matched or a.classes == 100 or a.arm in ("Z", "P", "L")
    net = build(a.arm, a.seed, a.classes, matched).to(device, memory_format=torch.channels_last)
    tr, val = sets(a.classes, a.data, device, a.download, a.smoke)
    opt = torch.optim.SGD(net.parameters(), lr=.1, momentum=.9, weight_decay=.0005)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200)
    loss = torch.nn.CrossEntropyLoss(label_smoothing=.1)
    cfg = dict(arm=a.arm, seed=a.seed, matched=matched, classes=a.classes, split_seed=2026,
               epochs=1 if a.smoke else 200, smoke=a.smoke, batch=128, lr=.1, momentum=.9,
               weight_decay=.0005, smoothing=.1, precision="BF16" if bf16 else "FP32",
               params=sum(t.numel() for t in net.parameters()), torch=str(torch.__version__))
    a.out.mkdir(parents=True, exist_ok=False)
    print(json.dumps(cfg), flush=True)
    torch.manual_seed(a.seed)
    best = -1
    history = []

    def save(name, full=False):
        state = dict(config=cfg, epoch=e, model=net.state_dict(), alpha=alpha)
        if full:
            state.update(optimizer=opt.state_dict(), scheduler=sch.state_dict(),
                         cpu_rng=torch.get_rng_state(), history=history, best=best,
                         cuda_rng=torch.cuda.get_rng_state(device) if bf16 else None)
        tmp = a.out / (name + ".tmp")
        torch.save(state, tmp)
        tmp.replace(a.out / (name + ".pt"))

    for e in range(1, cfg["epochs"]+1):
        start = time.monotonic()
        alpha = None if a.arm == "L" else .5
        if a.arm == "P":
            alpha = min(.5, max(0., (180-e)/160.))
            for b in gated_triple.blocks(net):
                b.alpha = alpha
        if a.arm == "A" and e in (114,115):
            capture = True
        else:
            capture = False
        row = dict(epoch=e, lr=opt.param_groups[0]["lr"], alpha=alpha)
        rng = torch.cuda.get_rng_state(device) if bf16 else torch.get_rng_state()
        row["rng_start"] = hashlib.sha256(rng.cpu().numpy().tobytes()).hexdigest()
        try:
            row["train"] = epoch(net, tr, 128, loss, bf16, opt)
            if a.arm == "L":
                alpha = [b.strength().detach().item() for b in gated_triple.blocks(net)]
                row["alpha"] = alpha
            if capture:
                save(f"preval{e}")
            row["validation"] = epoch(net, val, 128, loss, bf16)
            if a.arm in ("G","P","Z","L") and (e == cfg["epochs"] or e in (10,25,50,75,100,125,150,175)):
                d = prune(net).to(memory_format=torch.channels_last)
                row["deleted"] = epoch(d, val, 128, loss, bf16)
        except Exception as err:
            save("failure", full=True)
            (a.out / "failure.json").write_text(json.dumps({"epoch":e,"error":str(err)}))
            raise
        sch.step()
        row["seconds"] = time.monotonic()-start
        history.append(row)
        if row["validation"]["correct"] > best:
            best = row["validation"]["correct"]
            save("best")
        if a.snapshots and e in (10,25,50,75,100,125,150,175,200):
            save(f"epoch{e}")
        save("last", full=True)
        tmp = a.out / "metrics.tmp"
        tmp.write_text(json.dumps(dict(config=cfg,history=history), allow_nan=False))
        tmp.replace(a.out / "metrics.json")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
