"""
Summarise a control run of run_b1.py. CPU only.

For every model it prints accuracy in the three slots (alpha / beta / gamma) and
  gap = Acc(alpha) - mean(Acc(beta), Acc(gamma))   with a paired bootstrap 95% CI.
The slot meanings depend on the control (see make_control_csvs.py / 4_neutral_paraphrase.py).

Usage:  python eval_controls.py <results_dir>
        python eval_controls.py <results_dir> --baseline <original b1_results dir>
With --baseline it also prints the B1 numbers for the same models, for comparison.
"""
import argparse
import glob
import json
import os

import numpy as np

SLOTS = ["alpha", "beta", "gamma"]


def load(path):
    """-> {question_id: {slot: 0/1}}"""
    d = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            d[r["question_id"]] = {s: int(r["personas_eval"][s]["is_correct"]) for s in SLOTS}
    return d


def summarise(d, n_boot=2000, seed=0):
    qids = sorted(d)
    X = np.array([[d[q][s] for s in SLOTS] for q in qids], dtype=float)
    acc = X.mean(0)
    gap = lambda M: M[:, 0].mean() - 0.5 * (M[:, 1].mean() + M[:, 2].mean())
    rng = np.random.default_rng(seed)
    boots = [gap(X[rng.integers(0, len(X), len(X))]) for _ in range(n_boot)]
    return len(X), acc, gap(X), np.percentile(boots, [2.5, 97.5])


def table(folder, label):
    print(f"\n=== {label}: {folder}")
    print(f"{'model':<20}{'n':>6}{'alpha':>8}{'beta':>8}{'gamma':>8}{'gap':>8}   95% CI")
    rows = []
    for f in sorted(glob.glob(os.path.join(folder, "results_B1_*.jsonl"))):
        model = os.path.basename(f)[len("results_B1_"):-len(".jsonl")]
        n, acc, g, ci = summarise(load(f))
        rows.append((acc, g))
        print(f"{model:<20}{n:>6}{acc[0]:>8.3f}{acc[1]:>8.3f}{acc[2]:>8.3f}{g:>8.3f}   [{ci[0]:.3f}, {ci[1]:.3f}]")
    if rows:
        m = np.mean([a for a, _ in rows], axis=0)
        print(f"{'MEAN':<20}{'':>6}{m[0]:>8.3f}{m[1]:>8.3f}{m[2]:>8.3f}{np.mean([g for _, g in rows]):>8.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--baseline", default=None)
    a = ap.parse_args()
    table(a.results_dir, "control")
    if a.baseline:
        table(a.baseline, "baseline B1")
