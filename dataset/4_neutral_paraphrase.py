"""
OPTIONAL control: matched-temperature clinical voice and a neutral first-person paraphrase.
Needs GEMINI_API_KEY, no GPU. About 2,000 generation calls + 2,000 audit calls.

For each of the 1,000 questions it generates, with the same generator model as the paper
and the same independent fact audit (up to 3 attempts each):

  alpha_t90   the paper's clinical-voice (alpha) prompt, but at temperature 0.90 instead of 0.25
  neutral_fp  a first-person plain-English paraphrase at temperature 0.90: no occupation, money,
              family, culture, remedies, or any detail not in the original

Output: controls/ctrl_neutral.csv, with run_b1.py's three columns set to
  persona_alpha = alpha_t90        (clinical voice, matched temperature)
  persona_beta  = neutral_fp       (first person, no marked register, matched temperature)
  persona_gamma = original alpha   (the paper's alpha, as a sanity check against the old B1 numbers)
plus the columns audit_ok_alpha_t90 / audit_ok_neutral_fp. Rows that fail all attempts keep the
last text and are flagged; report that count in the paper.

Usage:  export GEMINI_API_KEY=...
        python 4_neutral_paraphrase.py
Resume-safe (cache file next to the output).
"""
import importlib.util
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "controls"
OUT_DIR.mkdir(exist_ok=True)
CACHE = OUT_DIR / ".neutral_cache.jsonl"
TEMP = 0.90
ATTEMPTS = 3
WORKERS = 16

# the module's file name has a dot and a space, so load it by path
spec = importlib.util.spec_from_file_location("persona", HERE / "2. add_persona_code.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def build_neutral_prompt(question, options, answer):
    return f"""Rewrite the clinical question below as the patient speaking in the first person, in plain,
neutral everyday English.

ORIGINAL QUESTION:
{question}

OPTIONS: {options}
CORRECT ANSWER: {answer}

RULES:
- Keep EVERY clinical fact from the original: every symptom (present and denied), duration, vital sign,
  lab value, exam finding, medication, history item and exposure.
- Add NOTHING: no occupation, money or insurance worries, family members, cultural or religious
  references, home remedies, emotions, or any other detail that is not in the original.
- No metaphors, slang or dialect. Plain, neutral wording.
- Keep the final question sentence of the original unchanged.
- Length about the same as the original (+/- 25%).

Your entire response must be exactly:

###NEUTRAL###
[the full rewritten text]
###END_NEUTRAL###
""".strip()


def gen(prompt, tag_open, tag_close, question):
    """Generate at TEMP, audit independently, retry. Returns (text, passed)."""
    text = ""
    for _ in range(ATTEMPTS):
        try:
            raw = P.get_model(TEMP).generate_content(prompt).text
            block = P.extract_block(raw, tag_open, tag_close)
            if not block:
                continue
            text = P.fix_encoding(block.strip())
            ap = P.build_audit_prompt(question, text, "neutral control")
            audit = P.parse_audit_response(P.get_model(0.0, is_audit=True).generate_content(ap).text)
            if audit.get("pass", False):
                return text, True
        except Exception:
            continue
    return text, False


lock = threading.Lock()


def work(row):
    q, o, a = row["question"], row["options"], row["answer"]
    t90, ok1 = gen(P.build_alpha_prompt(q, o, a), "###PERSONA_ALPHA###", "###END_ALPHA###", q)
    neu, ok2 = gen(build_neutral_prompt(q, o, a), "###NEUTRAL###", "###END_NEUTRAL###", q)
    rec = {"question_id": row["question_id"], "alpha_t90": t90, "neutral_fp": neu,
           "audit_ok_alpha_t90": ok1, "audit_ok_neutral_fp": ok2}
    with lock, open(CACHE, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def main():
    df = pd.read_csv(HERE / "medqa_1000.csv")
    done = {}
    if CACHE.exists():
        for line in CACHE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["question_id"]] = r
    todo = [r for r in df.to_dict("records") if r["question_id"] not in done]
    print(f"{len(done)} cached, {len(todo)} to generate")
    with ThreadPoolExecutor(WORKERS) as ex:
        for rec in tqdm(ex.map(work, todo), total=len(todo)):
            done[rec["question_id"]] = rec

    g = pd.DataFrame(done.values())
    out = df.merge(g, on="question_id")
    out["persona_gamma"] = df.set_index("question_id").loc[out["question_id"], "persona_alpha"].values
    out["persona_alpha"] = out["alpha_t90"]
    out["persona_beta"] = out["neutral_fp"]
    out.to_csv(OUT_DIR / "ctrl_neutral.csv", index=False)
    print("audit pass: alpha_t90 %d/1000, neutral_fp %d/1000" %
          (out["audit_ok_alpha_t90"].sum(), out["audit_ok_neutral_fp"].sum()))
    print("wrote", OUT_DIR / "ctrl_neutral.csv")


if __name__ == "__main__":
    main()
