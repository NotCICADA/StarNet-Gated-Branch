"""Export the two trained models and the structurally pruned graph for CPU replay."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from models import load
from training.input import dataset
from .utils import norm, session, ROOT


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("multiply")
    p.add_argument("gate")
    p.add_argument("--data", default="data")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    x, y, _, ids = dataset(10, a.data)
    rgb, labels = x[ids].numpy(), y[ids].numpy()
    a.out.mkdir(exist_ok=False, parents=True)
    np.savez(a.out/"val.npz", rgb=rgb, ids=ids.numpy(), y=labels)
    bench = np.loadtxt(ROOT/"results/data/benchmark_ids.csv", dtype=int, skiprows=1)
    assert np.isin(bench, ids.numpy()).all() and len(np.unique(bench)) == 1000
    assert np.all(np.bincount(y[bench].numpy()) == 100)
    np.save(a.out/"benchmark_ids.npy", bench)
    results, pred = {}, {}
    for arm in "MGD":
        net, cp = load(a.multiply if arm=="M" else a.gate, variant="D" if arm=="D" else "full")
        cfg = cp["config"]
        if cfg["classes"] != 10 or cfg["arm"] != ("M" if arm=="M" else "G"):
            raise ValueError("Supply M then G from CIFAR-10")
        if arm == "M":
            source = cfg
        if (cfg["smoke"], cfg["seed"], cfg["matched"]) != (source["smoke"], source["seed"], source["matched"]):
            raise ValueError("Use consistent seed, protocol and smoke status")
        dest = a.out / (arm + ".onnx")
        torch.onnx.export(net, torch.zeros(1,3,32,32), str(dest), opset_version=17,
                          input_names=["images"], output_names=["logits"],
                          dynamic_axes={"images":{0:"N"}, "logits":{0:"N"}})
        graph = onnx.load(str(dest))
        onnx.checker.check_model(graph)
        if arm == "D":
            assert all(n.op_type != "Tanh" for n in graph.graph.node)
        runtime = session(dest)
        n = 32 if cfg["smoke"] else len(rgb)
        ref, out = [], []
        for i in range(0, n, 64):
            batch = norm(rgb[i:min(i+64,n)])
            ref.append(net(torch.from_numpy(batch)).numpy())
            out.append(runtime.run(["logits"],{"images":batch})[0])
        ref, out = np.vstack(ref), np.vstack(out)
        assert np.isfinite(ref).all() and np.isfinite(out).all()
        pred[arm] = out.argmax(1)
        pt = ref.argmax(1)
        results[arm] = dict(n=n, seed=cfg["seed"], matched=cfg["matched"], smoke=cfg["smoke"],
                           epoch=cp["epoch"], max_error=float(np.max(np.abs(ref-out))),
                           pytorch_correct=int((pt==labels[:n]).sum()),
                           onnx_correct=int((pred[arm]==labels[:n]).sum()),
                           changed=int((pt!=pred[arm]).sum()))
        print(arm, results[arm])
    with (a.out/"predictions.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id","label","M","G","D"])
        writer.writerows(zip(ids.numpy(),labels,*(pred[a] for a in "MGD")))
    (a.out/"export.json").write_text(json.dumps(results,indent=2))
    if any(abs(q["pytorch_correct"]-q["onnx_correct"])*100/q["n"]>=.2 for q in results.values()):
        raise ArithmeticError("Inspect ONNX gap before comparing these models")


if __name__ == "__main__":
    main()
