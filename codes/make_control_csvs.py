"""
Build the two control datasets for run_b1.py. CPU only, no API, runs in seconds.

run_b1.py reads the columns persona_alpha / persona_beta / persona_gamma, so each
control is just medqa_1000.csv with those three columns swapped for different text.

  ctrl_orig_appended.csv   alpha = the ORIGINAL MedQA vignette (no rewrite at all)
                           beta  = patient narrative (beta) + original vignette
                           gamma = patient narrative (gamma) + original vignette
      -> alpha vs beta/gamma: does the narrative hurt even when every original sentence
         is present, and compared with an untouched, generation-free control?

  ctrl_qstem.csv           alpha/beta/gamma = the usual retelling + the canonical question sentence
      -> B1 given the same question sentence that the rewrite pipeline gets.

Usage:  python make_control_csvs.py
"""
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "dataset" / "medqa_1000.csv"
OUT = ROOT / "dataset" / "controls"

# Copied from rerun_ns_stem.py (the function the paper's pipelines use), so the
# question sentence is identical to the one the pipelines see.
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_LAB_TAIL = re.compile(r"\d[\d.,]*\s*(?:mg/dL|mEq/L|mmol/L|mOsm/kg|IU/L|U/L|g/dL|/hpf|/mm3|%|μm3|pg/cell)\)?|\b(?:Positive|Negative|Many)\b\)?")
_QWORD = re.compile(r"\b(Which|What|Where|Why|How|Who|When|In which|At which|Based on|Given|Assuming|If)\b")


def question_stem(question: str) -> str:
    text = re.sub(r"\s+", " ", (question or "").strip()).rstrip("\"' ")
    q = text.rfind("?")
    if q != -1:
        head = text[:q]
        starts = [m.start() for m in _QWORD.finditer(head)]
        sent_start = max(head.rfind(". "), head.rfind("! "), head.rfind("? "))
        if starts and starts[-1] > sent_start:
            stem = text[starts[-1]:q + 1]
        else:
            stem = text[sent_start + 2 if sent_start != -1 else 0:q + 1].strip()
        lab_end = list(_LAB_TAIL.finditer(stem))
        if len(stem.split()) > 25 and lab_end:
            stem = stem[lab_end[-1].end():].strip()
        return stem
    sents = [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]
    return sents[-1] if sents else text


def main():
    OUT.mkdir(exist_ok=True)
    with open(SRC, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        cols = list(rows[0].keys())
    assert len(rows) == 1000, len(rows)

    appended, qstem = [], []
    for r in rows:
        stem = question_stem(r["question"])

        a = dict(r)
        a["persona_alpha"] = r["question"]
        a["persona_beta"] = r["persona_beta"] + "\n\n" + r["question"]
        a["persona_gamma"] = r["persona_gamma"] + "\n\n" + r["question"]
        appended.append(a)

        q = dict(r)
        for p in ["alpha", "beta", "gamma"]:
            t = r[f"persona_{p}"]
            # skip the sentence if the narrative already ends with it verbatim
            q[f"persona_{p}"] = t if t.rstrip().endswith(stem) else t.rstrip() + "\n\n" + stem
        qstem.append(q)

    for name, data in [("ctrl_orig_appended.csv", appended), ("ctrl_qstem.csv", qstem)]:
        with open(OUT / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(data)
        print("wrote", OUT / name)
    print("example stem:", question_stem(rows[0]["question"]))


if __name__ == "__main__":
    main()
