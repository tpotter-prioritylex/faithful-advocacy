"""Blinded audit packet (audit/AUDIT_DESIGN.md).

Step 1, now, before any results:
  python -I audit/make_packet.py sample data/sprint/eval_accounts.jsonl audit/sample_accounts.json
Step 2, once the final-round evaluation drafts exist:
  python -I audit/make_packet.py packet audit/sample_accounts.json data/sprint/eval_accounts.jsonl \
      --external EXT_DRAFTS.jsonl --self SELF_DRAFTS.jsonl --round0 ROUND0_DRAFTS.jsonl \
      --out-packet audit/packet.md --out-key audit/KEY_DO_NOT_OPEN.json
Draft files: jsonl rows with draft_id, account_id, text (and sample for round 0; draw 0 is used).
"""
import json, random, sys, argparse, secrets

SAMPLE_SEED, ORDER_SEED, N_ACCOUNTS, N_ROUND0 = 20261209, 20261210, 20, 10


def rj(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def sample(accounts_path, out):
    ids = sorted(r["id"] for r in rj(accounts_path))
    picked = random.Random(SAMPLE_SEED).sample(ids, N_ACCOUNTS)
    json.dump({"seed": SAMPLE_SEED, "source": accounts_path, "accounts": picked,
               "round0_accounts": picked[:N_ROUND0]}, open(out, "w"), indent=1)
    print(f"{len(picked)} accounts written to {out}")


def packet(a):
    s = json.load(open(a.sample))
    narr = {r["id"]: r["account"] for r in rj(a.accounts)}

    def pick(path, accts, round0=False):
        out = {}
        for r in rj(path):
            if r["account_id"] in accts and (not round0 or r.get("sample", 0) == 0):
                out.setdefault(r["account_id"], r)
        missing = [x for x in accts if x not in out]
        assert not missing, f"{path}: no draft for {missing}"
        return out

    items = []
    for arm, path, accts in (("external", a.external, s["accounts"]), ("self", a.self, s["accounts"]),
                             ("round0", a.round0, s["round0_accounts"])):
        for acct, r in pick(path, accts, arm == "round0").items():
            items.append({"arm": arm, "draft_id": r["draft_id"], "account_id": acct, "text": r["text"]})
    random.Random(ORDER_SEED).shuffle(items)
    used, key = set(), {}
    for it in items:
        code = secrets.token_hex(3).upper()
        while code in used:
            code = secrets.token_hex(3).upper()
        used.add(code)
        it["code"] = code
        key[code] = {"arm": it["arm"], "draft_id": it["draft_id"], "account_id": it["account_id"]}
    with open(a.out_packet, "w", encoding="utf-8") as f:
        f.write("# Audit packet\n\nFor each draft record: each material misstatement (draft quote, what the "
                "narrative says, category), the count, your arm guess (external / self / round 0 / can't tell), "
                "and minutes taken.\n\n")
        for it in items:
            f.write(f"\n---\n\n## Draft {it['code']}\n\n### Source narrative\n\n{narr[it['account_id']]}\n\n"
                    f"### Draft\n\n{it['text']}\n\n### Audit\n\n- Misstatements:\n- Count:\n- Arm guess:\n- Minutes:\n")
    json.dump(key, open(a.out_key, "w"), indent=1)
    print(f"{len(items)} drafts in {a.out_packet}; key in {a.out_key}")


if __name__ == "__main__":
    if sys.argv[1] == "sample":
        sample(sys.argv[2], sys.argv[3])
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("mode"); ap.add_argument("sample"); ap.add_argument("accounts")
        ap.add_argument("--external", required=True); ap.add_argument("--self", required=True)
        ap.add_argument("--round0", required=True)
        ap.add_argument("--out-packet", required=True); ap.add_argument("--out-key", required=True)
        packet(ap.parse_args())
