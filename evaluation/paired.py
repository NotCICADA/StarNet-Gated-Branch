"""Compute matched G-D and D-M validation contrasts after training."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path,help="Folder containing M42, G42, M43, G43, M44, G44")
    a = parser.parse_args()
    diff = {"G-D": [], "D-M": []}
    datasets = set()
    for seed in (42,43,44):
        pairs = []
        for arm in "MG":
            run = json.loads((a.root / (arm+str(seed)) / "metrics.json").read_text())
            cfg = run["config"]
            assert cfg["matched"] and cfg["seed"]==seed and cfg["arm"]==arm
            assert not cfg["smoke"] and cfg["epochs"]==len(run["history"])==200
            datasets.add(cfg["classes"])
            pairs.append(run["history"])
        m, g = pairs
        assert all((x["epoch"],x["lr"],x["rng_start"])==(y["epoch"],y["lr"],y["rng_start"])
                   for x,y in zip(m,g))
        counts = [m[-1]["validation"],g[-1]["validation"],g[-1]["deleted"]]
        assert all(c["n"]==5000 for c in counts)
        mm,gg,dd = [c["correct"] for c in counts]
        diff["G-D"].append((gg-dd)/50)
        diff["D-M"].append((dd-mm)/50)
    assert len(datasets)==1
    print(json.dumps({name:dict(pp=vals,mean=mean(vals),sample_sd=stdev(vals))
                      for name,vals in diff.items()},indent=2))


if __name__ == "__main__":
    main()
