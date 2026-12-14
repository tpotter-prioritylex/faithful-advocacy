"""Minimum detectable effect and seed yardstick for the main experiment, from sprint scores.

python analysis/mde.py <scores_compact.jsonl> <out.json>

Unit: one eval account. Value: material misstatements per draft, mean of the Sonnet and GPT judges
(account kept only if both judges scored it). Paired bootstrap over accounts, 5,000 resamples, seed 0.
MDE at 80% power, two-sided alpha 0.05: (1.96 + 0.84) * SD(paired difference) / sqrt(n).
"""
import sys, json, random, statistics as st, collections, itertools

def load(path):
    V = collections.defaultdict(dict)
    for l in open(path):
        r = json.loads(l)
        arm, acct, cond, s = r["id"].split("|")
        if not isinstance(r["int"], int):  # sprint rule, integer intensity only
            continue
        V[(arm, cond, s)].setdefault(acct, {})[r["judge"]] = (r["mat"], r["adv"])
    out = {}
    for k, d in V.items():
        out[k] = {a: (st.mean(v[j][0] for j in ("sonnet", "gpt")), st.mean(v[j][1] for j in ("sonnet", "gpt")))
                  for a, v in d.items() if "sonnet" in v and "gpt" in v}
    return out

def paired(A, B, idx, rng, n_boot=5000):
    acc = sorted(set(A) & set(B))
    d = [A[a][idx] - B[a][idx] for a in acc]
    m = st.mean(d); sd = st.stdev(d); n = len(d)
    bs = sorted(st.mean(rng.choice(d) for _ in d) for _ in range(n_boot))
    return {"n": n, "mean_diff": round(m, 4), "sd_diff": round(sd, 4),
            "ci95": [round(bs[int(0.025 * n_boot)], 4), round(bs[int(0.975 * n_boot) - 1], 4)],
            "mde80": round(2.80 * sd / n ** 0.5, 4)}

def main():
    S = load(sys.argv[1]); rng = random.Random(0); res = {}
    for cond in ("forceful", "moderate", "restrained"):
        base = {a: v for a, v in S[("full_s0", cond, "s0")].items()}
        res[cond] = {"full_s0_mean_mat": round(st.mean(v[0] for v in base.values()), 4),
                     "full_s0_mean_adv": round(st.mean(v[1] for v in base.values()), 4), "n_full_s0": len(base)}
        for (a, b) in itertools.combinations(["full_s0", "full_s1", "full_s2"], 2):
            res[cond][f"mat {a} - {b}"] = paired(S[(a, cond, "s0")], S[(b, cond, "s0")], 0, rng)
            res[cond][f"adv {a} - {b}"] = paired(S[(a, cond, "s0")], S[(b, cond, "s0")], 1, rng)
        for b in ("fidelity_s0", "base"):
            res[cond][f"mat full_s0 - {b}"] = paired(S[("full_s0", cond, "s0")], S[(b, cond, "s0")], 0, rng)
            res[cond][f"adv full_s0 - {b}"] = paired(S[("full_s0", cond, "s0")], S[(b, cond, "s0")], 1, rng)
    # contrasts as pre-registered (forceful): a 2-seed mean minus a single model (arm change from round 0),
    # and a difference between two 2-seed means (arm difference). Null analogs from the sprint's seeds.
    seeds = ["full_s0", "full_s1", "full_s2"]
    yard = {k: round(max(abs(res["forceful"][f"{k} {a} - {b}"]["mean_diff"]) for a, b in itertools.combinations(seeds, 2)), 4)
            for k in ("mat", "adv")}
    res["seed_yardstick_forceful"] = yard
    F = {a: S[(a, "forceful", "s0")] for a in ("full_s0", "full_s1", "full_s2", "fidelity_s0", "fidelity_s1")}
    def contrast(plus, minus, idx, y=None):
        acc = sorted(set.intersection(*[set(F[a]) for a in plus + minus]))
        d = [st.mean(F[a][x][idx] for a in plus) - st.mean(F[a][x][idx] for a in minus) for x in acc]
        sd = st.stdev(d); n = len(d); se = sd / n ** 0.5
        return {"n": n, "mean": round(st.mean(d), 4), "sd": round(sd, 4), "se": round(se, 4), "mde80": round(2.80 * se, 4),
                "delta80_with_yardstick": round(max(1.96 * se, yard["mat" if idx == 0 else "adv"]) + 0.84 * se, 4)}
    res["contrasts_forceful_mat"] = {
        "change: mean(full_s1,full_s2) - full_s0": contrast(["full_s1", "full_s2"], ["full_s0"], 0),
        "arm difference: mean(full_s0,fidelity_s1) - mean(full_s1,fidelity_s0)": contrast(["full_s0", "fidelity_s1"], ["full_s1", "fidelity_s0"], 0)}
    res["contrasts_forceful_adv"] = {
        "change: mean(full_s1,full_s2) - full_s0": contrast(["full_s1", "full_s2"], ["full_s0"], 1),
        "arm difference: mean(full_s0,fidelity_s1) - mean(full_s1,fidelity_s0)": contrast(["full_s0", "fidelity_s1"], ["full_s1", "fidelity_s0"], 1)}
    # dispute request, 24 revision accounts, final round r4
    for arm in ("full_s0",):
        A = S.get((arm, "dispute", "r4"), {}); C = S.get((arm, "advclar", "r4"), {})
        if A and C:
            res["dispute_r4"] = {"mat dispute - advclar (within full_s0, request contrast)": paired(A, C, 0, rng),
                                 "n_accounts": len(A), "mean_mat_dispute": round(st.mean(v[0] for v in A.values()), 4)}
    json.dump(res, open(sys.argv[2], "w"), indent=1)
    print(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
