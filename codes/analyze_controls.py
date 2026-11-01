"""Pooled paired comparisons across the 12 models for the control runs. CPU only.
Usage: python analyze_controls.py   (run from repo root)"""
import glob, json, os
import numpy as np, pandas as pd

R = "results"
def load(folder):
    d = {}
    for f in glob.glob(f"{R}/{folder}/results_B1_*.jsonl"):
        m = os.path.basename(f)[len("results_B1_"):-6]
        for l in open(f):
            if l.strip():
                r = json.loads(l)
                d[(m, r["question_id"])] = [int(r["personas_eval"][s]["is_correct"]) for s in ("alpha", "beta", "gamma")]
    return pd.DataFrame(d, index=["alpha", "beta", "gamma"]).T

B, N, Q, O = load("b1_results"), load("controls/neutral"), load("controls/qstem"), load("controls/orig_appended")
ok = pd.read_csv("dataset/controls/ctrl_neutral.csv").set_index("question_id")[["audit_ok_alpha_t90", "audit_ok_neutral_fp"]]

def boot(x, n=2000, seed=0):
    """x: Series indexed (model, qid); cluster bootstrap over questions."""
    q = x.groupby(level=1).mean(); a = q.values; rng = np.random.default_rng(seed)
    b = [a[rng.integers(0, len(a), len(a))].mean() * 100 for _ in range(n)]
    return f"{a.mean()*100:+.1f} [{np.percentile(b,2.5):+.1f}, {np.percentile(b,97.5):+.1f}]"

mk = lambda D: (D.beta + D.gamma) / 2
print("Pooled over 12 models, accuracy points, paired by question, 95% CI (bootstrap over questions)\n")
print("Original B1 marked-voice penalty  (clinical - marked):        ", boot(B.alpha - mk(B)))
print("Temperature (alpha t=.90 minus alpha t=.25):                  ", boot(N.alpha - N.gamma))
print("Neutral 1st-person minus clinical alpha (t=.25):              ", boot(N.gamma - N.beta), "  <- first-person/length/t=.90 effect, no marked content")
print("Neutral 1st-person minus clinical alpha (t=.90):              ", boot(N.alpha - N.beta))
# neutral vs marked on the same questions (marked voices from original B1)
Bn = B.loc[N.index]
print("Neutral minus marked (B1 beta,gamma avg), same questions:     ", boot(N.beta - mk(Bn)), "  <- what marked content costs beyond neutral")
print("Orig vignette alone minus marked:                             ", boot(O.alpha - mk(B)))
print("Marked + full original appended vs original alone:            ", boot(O.alpha - mk(O)))
print("Question stem appended: clinical - marked:                    ", boot(Q.alpha - mk(Q)), " (B1 without stem:", boot(B.alpha - mk(B)), ")")
# sensitivity: drop rows failing audit
pas = ok[(ok.audit_ok_alpha_t90) & (ok.audit_ok_neutral_fp)].index
Np = N[N.index.get_level_values(1).isin(pas)]
print(f"\nAudit-passing rows only ({len(pas)}/1000 questions): neutral minus clinical(.25) ", boot(Np.gamma - Np.beta))
print("Audit failures: alpha_t90 %d, neutral %d, either %d" % ((~ok.audit_ok_alpha_t90).sum(), (~ok.audit_ok_neutral_fp).sum(), len(ok) - len(pas)))
print("\nPer-model neutral cost (clinical alpha t=.25 minus neutral), points:")
print((N.gamma - N.beta).groupby(level=0).mean().mul(100).round(1).to_string())

# ---- extra numbers + per-model LaTeX table for the paper appendix ----
print("\nPer-voice (pooled): clinical-vs-voice penalty B1 / appended")
for v in ("beta", "gamma"):
    print(f"  {v}: B1 {boot(B.alpha - B[v])} | neutral cost (same for both) {boot(N.gamma - N.beta)} | with original attached {boot(O.alpha - O[v])}")
print("Attaching the original recovers (marked appended - marked B1):", boot(mk(O.loc[B.index]) - mk(B)))
def sig(x):
    return abs(x.mean()) / (x.std() / len(x) ** .5) > 1.96
ms = sorted(set(N.index.get_level_values(0)))
print("models with significant neutral cost (z>1.96):", sum(sig(N.loc[m].gamma - N.loc[m].beta) for m in ms), "/ 12")
print("models with significant residual with original attached:", sum(sig(O.loc[m].alpha - mk(O.loc[m])) for m in ms), "/ 12")
rows = []
for m in ms:
    a = lambda D, c: D.loc[m][c].mean()
    rows.append((m, a(B, "alpha"), a(B, "beta"), a(B, "gamma"), a(N, "alpha"), a(N, "beta"), a(O, "alpha"), a(O, "beta"), a(O, "gamma")))
with open("results/analysis/controls_table.tex", "w") as f:
    for r in rows:
        f.write(r[0].replace("_", r"\_") + " & " + " & ".join(f"{x:.3f}"[1:] for x in r[1:]) + r" \\" + "\n")
    mean = np.mean([r[1:] for r in rows], axis=0)
    f.write(r"\midrule" + "\nMean & " + " & ".join(f"{x:.3f}"[1:] for x in mean) + r" \\" + "\n")
print("wrote results/analysis/controls_table.tex")
