"""Replace one or more methods' results in a run directory with those from a re-run (amendment A3).

python experiments/merge_runs.py --base results/primary_A2 --override results/primary_A2_cqrfix --out results/primary_final
The base directory is left untouched; the merged copy goes to --out.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--override", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base, ov, out = Path(a.base), Path(a.override), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    s_ov = pd.read_csv(ov / "summary.csv")
    meths = sorted(s_ov.method.unique())
    keys = set(zip(s_ov.method, s_ov.seed))   # (method, seed) pairs in the override replace the base rows

    def merge(b, o):
        drop = [(m, sd) in keys for m, sd in zip(b.method, b.seed)]
        return pd.concat([b[~pd.Series(drop, index=b.index)], o], ignore_index=True)

    merge(pd.read_csv(base / "summary.csv"), s_ov).to_csv(out / "summary.csv", index=False)
    merge(pd.read_csv(base / "per_object.csv"), pd.read_csv(ov / "per_object.csv")).to_csv(out / "per_object.csv", index=False)
    ps = pd.read_csv(base / "per_sample_seed0.csv.gz")
    if not (ov / "per_sample_seed0.csv.gz").exists():
        ps.to_csv(out / "per_sample_seed0.csv.gz", index=False)
        json.dump({"merged": [str(base), str(ov)]}, open(out / "meta.json", "w"), indent=2)
        print("merged (no seed-0 samples in override) ->", out)
        return
    po = pd.read_csv(ov / "per_sample_seed0.csv.gz")
    assert len(ps) == len(po) and (ps.t_k.to_numpy() == po.t_k.to_numpy()).all(), "sample order differs"
    for m in meths:
        for c in (f"cov|{m}", f"wS|{m}"):
            ps[c] = po[c]
    ps.to_csv(out / "per_sample_seed0.csv.gz", index=False)
    meta = json.loads((base / "meta.json").read_text())
    meta["merged_from"] = {"base": str(base), "override": str(ov), "methods_replaced": meths}
    json.dump(meta, open(out / "meta.json", "w"), indent=2)
    shutil.copy(ov / "meta.json", out / "override_meta.json")
    print("replaced", meths, "->", out)


if __name__ == "__main__":
    main()
