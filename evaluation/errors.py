"""Count changed predictions independently of the accuracy difference."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def compare(rows, before="G", after="D"):
    count = Counter(n=0, lost=0, gained=0, other=0, both_correct=0, both_wrong=0)
    ids = set()
    for r in rows:
        assert r["id"] not in ids
        ids.add(r["id"])
        a,b,y = r[before],r[after],r["label"]
        count["n"] += 1
        if a == y == b:
            count["both_correct"] += 1
        elif a == y:
            count["lost"] += 1
        elif b == y:
            count["gained"] += 1
        else:
            count["both_wrong"] += 1
            count["other"] += int(a != b)
    count["changed"] = count["lost"]+count["gained"]+count["other"]
    count["net_correct"] = count["gained"]-count["lost"]
    return count


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv",type=Path,nargs="?",default=Path("results/data/stage_ids.csv"))
    a = p.parse_args()
    with a.csv.open(encoding="utf-8-sig") as f:
        print(json.dumps(compare(csv.DictReader(f)),indent=2))
