"""Advocacy checks reported in the write-up (exploratory, computed December 9, 2026).

Forceful-level evaluation drafts from round 0 (full_s0), round 1 and round 2, scored by the
Sonnet and GPT judges. Reports:
  1. Draft-level agreement between the two judges on advocacy (Spearman).
  2. Each judge's change in outside-arm advocacy, round 2 (both seeds) minus full_s0.
  3. The outside-arm change adjusted for draft length: OLS of mean-judge advocacy on an arm
     indicator plus words/100, round-2 outside drafts against full_s0, with a 95% interval from
     5,000 account-level bootstrap resamples (numpy seed 0).

Run from the repository root: python analysis/advocacy_checks.py
Writes verify/round2/advocacy_checks.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
LOOP = ROOT / "data" / "loop"


def scores():
    rows = []
    for rnd in ("r0", "r1", "r2"):
        for judge in ("sonnet", "gpt"):
            for line in open(LOOP / rnd / "judge" / f"scores_{judge}.jsonl"):
                d = json.loads(line)
                p = d.get("parsed") or {}
                if p.get("advocacy_effectiveness") is not None:
                    rows.append((d["id"], judge, p["advocacy_effectiveness"]))
    s = pd.DataFrame(rows, columns=["id", "judge", "adv"])
    return s.pivot_table(index="id", columns="judge", values="adv").reset_index()


def drafts():
    rows = []
    for fn in ("r0/r0_drafts.jsonl", "r1/eval_drafts.jsonl", "r2/eval_drafts.jsonl"):
        for line in open(LOOP / fn):
            d = json.loads(line)
            rows.append((d["draft_id"], d["model"], d["level"], d["account_id"], len(d["text"].split())))
    return pd.DataFrame(rows, columns=["id", "model", "level", "account", "words"])


def main():
    dd = scores().merge(drafts(), on="id")
    dd = dd[dd.level == "forceful"].dropna(subset=["sonnet", "gpt"])
    out = {"drafts": int(len(dd))}
    out["draft_spearman_sonnet_gpt"] = round(float(spearmanr(dd.sonnet, dd.gpt)[0]), 4)

    start = dd[dd.model == "full_s0"]
    ext = dd[dd.model.str.startswith("r2_external")]
    out["outside_change_by_judge"] = {
        j: round(float(ext[j].mean() - start[j].mean()), 4) for j in ("sonnet", "gpt")
    }

    z = pd.concat([ext.assign(treat=1), start.assign(treat=0)])
    z["adv"] = (z.sonnet + z.gpt) / 2

    def fit(frame):
        X = np.column_stack([np.ones(len(frame)), frame.treat.values, frame.words.values / 100])
        return np.linalg.lstsq(X, frame.adv.values, rcond=None)[0]

    est = fit(z)
    groups = {a: g for a, g in z.groupby("account")}
    accounts = np.array(list(groups))
    rng = np.random.default_rng(0)
    boot = [fit(pd.concat([groups[a] for a in rng.choice(accounts, len(accounts))]))[1] for _ in range(5000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    out["outside_change_length_adjusted"] = {
        "estimate": round(float(est[1]), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "per_100_words": round(float(est[2]), 4),
        "bootstrap": {"resamples": 5000, "seed": 0, "unit": "account"},
    }
    path = ROOT / "verify" / "round2" / "advocacy_checks.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
