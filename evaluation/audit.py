"""Independent checks of the shipped validation evidence using only the standard library."""
import csv
import hashlib
from pathlib import Path
from statistics import mean, stdev
from .errors import compare

root = Path(__file__).resolve().parents[1]/"results"


def rows(name, folder="data"):
    with (root/folder/(name+".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def eq(a,b):
    if abs(float(a)-float(b)) > 1e-6:
        raise ValueError((a,b))


def audit():
    if not __debug__:
        raise RuntimeError("Run the checks without Python -O")
    for line in (root/"SHA256SUMS").read_text().splitlines():
        h, name = line.split("  ",1)
        assert hashlib.sha256((root/name).read_bytes()).hexdigest() == h, name
    seeds = ("42","43","44")
    master = {(r["model"],r["seed"]): r for r in rows("experiment_master")}
    assert len(master)==24 and master["A","43"]["status"]=="failed@115"
    for r in rows("model_summary"):
        scores = [master[r["model"],s]["epoch200_pct"] for s in seeds]
        vals = [float(v) for v in scores if v]
        eq(len(vals),r["complete"])
        if len(vals)==3:
            eq(mean(vals),r["mean"])
            eq(stdev(vals),r["sd"])
        else:
            assert r["mean"]==r["sd"]=="" and r["model"]=="A"
    for r in rows("paired_comparison"):
        diffs = []
        for s in seeds:
            def diff(pair):
                a,b = pair.split("-")
                return float(master[a,s]["epoch200_pct"])-float(master[b,s]["epoch200_pct"])
            if not r["s"+s]:
                assert s=="43" and "A" in r["contrast"]
                continue
            v = diff("AB-A")-diff("B-M") if r["contrast"].startswith("(") else diff(r["contrast"])
            eq(v,r["s"+s])
            diffs.append(v)
        eq(len(diffs),r["n"])
        if len(diffs)==3:
            eq(mean(diffs),r["mean"])
            eq(stdev(diffs),r["sd"])
    c10 = {r["seed"]:r for r in rows("paired")}
    c100 = rows("c100_by_id")
    assert len({r["id"] for r in c100})==len(c100)==5000
    scores = {}
    for s in seeds:
        for k in "MGD":
            scores["10",s,k] = int(c10[s][k+"_correct"])/50
        for k in "MGDAW":
            scores["100",s,k] = sum(row["fine"]==row[k+s] for row in c100)/50
    for r in rows("c100_pairs"):
        a,b = r["contrast"].split("-")
        n = r["dataset"].split("-")[1]
        v = [scores[n,s,a]-scores[n,s,b] for s in seeds]
        for s,d in zip(seeds,v):
            eq(d,r["seed"+s])
        eq(mean(v),r["mean"])
        eq(stdev(v),r["sd"])
    for r in rows("bn_summary","data_extra"):
        if r["metric"]=="D-M" and r["condition"] in ("native","new3"):
            v = [float(r["seed"+s]) for s in seeds]
            eq(mean(v),r["mean"])
            eq(stdev(v),r["sample_sd"])
            print("CIFAR-"+r["dataset"],r["condition"],"D-M",round(mean(v),3),"pp")
    robust = [r for r in rows("verified","data_extra") if r["条件"] not in ("干净图","四档平均")]
    assert len(robust)==12
    wins = []
    for r in robust:
        for k in "MW":
            eq(float(r["G_pct"])-float(r[k+"_pct"]),r["G-"+k+"_mean_pp"])
            eq(mean(float(r[f"G-{k}_{s}_pp"]) for s in seeds),r["G-"+k+"_mean_pp"])
        if float(r["G_pct"]) > max(float(r["M_pct"]),float(r["W_pct"])):
            wins.append(r["条件"])
    assert len(wins)==3
    c = compare(rows("stage_ids"))
    assert (c["n"],c["lost"],c["gained"],c["other"],c["net_correct"])==(5000,27,18,16,-9)
    assert all(int(r["disagree"])==0 for r in rows("device_pairs"))
    for r in rows("latency"):
        if r["trial"]=="pooled":
            eq(100*(1-float(r["D_p95"])/float(r["G_p95"])),r["saved_pct_p95"])
    for r in rows("r2_onset"):
        eq(sum(int(r[k]) for k in ["B5.abc","B5.project.bn","norm","pool"]),r["bad"])
    print("Verified source tables, paired contrasts, failures, robustness and deployment.")


if __name__ == "__main__":
    audit()
