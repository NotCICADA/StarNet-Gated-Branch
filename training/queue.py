"""Print commands by default. Each group writes its own fresh output tree."""
import argparse
import subprocess
import sys
from pathlib import Path

GROUPS = {"original":(10,("M","S","A","B","AB","G","W","R")),
          "depth":(10,("S4-32","S4-8")), "paired":(10,("M","G")),
          "controls":(10,("Z","P")), "c100":(100,("M","G","A","W"))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group",choices=GROUPS)
    p.add_argument("--run",action="store_true")
    p.add_argument("--download",action="store_true")
    p.add_argument("--data",default="data")
    p.add_argument("--root",type=Path,default=Path("runs"))
    a = p.parse_args()
    n, arms = GROUPS[a.group]
    failures = []
    for seed in (42,43,44):
        for arm in arms:
            out = a.root/a.group/f"{arm}{seed}"
            cmd = [sys.executable,"train.py","--data",a.data,"--arm",arm,"--seed",str(seed),
                   "--classes",str(n),"--out",str(out)]
            if a.group in ("paired","controls"):
                cmd.extend(["--matched","--snapshots"])
            if a.download:
                cmd.append("--download")
            print(subprocess.list2cmdline(cmd),flush=True)
            if a.run:
                if out.exists():
                    raise FileExistsError(f"{out} exists. Check it and use a new --root or run individual commands.")
                status = subprocess.run(cmd).returncode
                if status:
                    if not (out/"failure.json").exists():
                        raise SystemExit(status)
                    failures.append(str(out))
    if failures:
        raise SystemExit("Inspect the failed runs: "+", ".join(failures))


if __name__=="__main__":
    main()
