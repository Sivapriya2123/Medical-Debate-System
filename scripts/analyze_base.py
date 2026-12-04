"""Free experiments from the saved base run: scores, rounds (#5), early exit (#6), calibration (#11).

Usage: python -m scripts.analyze_base
"""
import json
from collections import Counter

from scipy.stats import binomtest
from sklearn.metrics import f1_score

from src.utils.config import ROOT

LABELS = ["yes", "no", "maybe"]


def load(name="base_run"):
    return [json.loads(line) for line in (ROOT / "results" / f"{name}.jsonl").open()]


def turns(rec, agent, rnd):
    for m in rec["transcript"]["messages"]:
        if m["agent"] == agent and m["round"] == rnd:
            return m
    return None


def vote(a, b):
    if a["position"] == b["position"]:
        return a["position"]
    return a["position"] if a["confidence"] >= b["confidence"] else b["position"]


def acc(preds, gold):
    return sum(p == g for p, g in zip(preds, gold)) / len(gold)


def mcnemar(a, b, gold):
    """Exact McNemar test: only questions where exactly one system is right count."""
    a_only = sum(x == g and y != g for x, y, g in zip(a, b, gold))
    b_only = sum(y == g and x != g for x, y, g in zip(a, b, gold))
    n = a_only + b_only
    p = binomtest(a_only, n, 0.5).pvalue if n else 1.0
    return a_only, b_only, p


def main():
    recs = load()
    gold = [r["gold"] for r in recs]
    out = {}

    # 1. Main scores
    print("\n== 1. Main scores ==")
    systems = {k: [r[k] for r in recs] for k in ("no_evidence", "rag", "debate_vote")}
    for k, p in systems.items():
        out[k] = {"accuracy": round(acc(p, gold), 4),
                  "macro_f1": round(f1_score(gold, p, labels=LABELS, average="macro"), 4),
                  "answers": dict(Counter(p))}
        print(f"{k:12s} acc={out[k]['accuracy']:.1%}  macroF1={out[k]['macro_f1']:.3f}  answers={out[k]['answers']}")
    print("gold answers:", dict(Counter(gold)))
    a_only, b_only, p = mcnemar(systems["debate_vote"], systems["rag"], gold)
    print(f"Debate vs RAG: debate-only right={a_only}, rag-only right={b_only}, McNemar p={p:.3f}")
    out["debate_vs_rag_mcnemar_p"] = round(p, 4)

    # 2. Doctors on their own
    for agent in ("doctor_a", "doctor_b"):
        p2 = [turns(r, agent, 2)["position"] for r in recs]
        out[f"{agent}_accuracy"] = round(acc(p2, gold), 4)
    print(f"\nDoctor A alone: {out['doctor_a_accuracy']:.1%}   Doctor B alone: {out['doctor_b_accuracy']:.1%}")

    # 3. #5 Does round 2 help?
    print("\n== #5 Round 1 vs round 2 ==")
    r1 = [vote(turns(r, "doctor_a", 1), turns(r, "doctor_b", 1)) for r in recs]
    r2 = systems["debate_vote"]
    changed = {a: sum(turns(r, a, 1)["position"] != turns(r, a, 2)["position"] for r in recs) / len(recs)
               for a in ("doctor_a", "doctor_b")}
    out["round1_vote_acc"], out["round2_vote_acc"] = round(acc(r1, gold), 4), round(acc(r2, gold), 4)
    out["position_changed"] = {k: round(v, 4) for k, v in changed.items()}
    print(f"Vote after round 1: {acc(r1, gold):.1%}   after round 2: {acc(r2, gold):.1%}")
    print(f"Changed answer in round 2: Doctor A {changed['doctor_a']:.1%}, Doctor B {changed['doctor_b']:.1%}")

    # 4. #6 Early exit replay
    print("\n== #6 Early exit (replayed) ==")
    out["early_exit"] = {}
    for t in (0.7, 0.8, 0.9):
        preds, exits = [], 0
        for r, v1, v2 in zip(recs, r1, r2):
            a, b = turns(r, "doctor_a", 1), turns(r, "doctor_b", 1)
            if a["position"] == b["position"] != "maybe" and min(a["confidence"], b["confidence"]) >= t:
                preds.append(v1)
                exits += 1
            else:
                preds.append(v2)
        saved = exits * 2 / (len(recs) * 4)
        out["early_exit"][t] = {"accuracy": round(acc(preds, gold), 4), "exited": exits, "doctor_calls_saved": round(saved, 4)}
        print(f"threshold {t}: accuracy {acc(preds, gold):.1%}, stopped early on {exits}/{len(recs)}, doctor calls saved {saved:.0%}")

    # 5. #11 Calibration
    print("\n== #11 Calibration (all doctor turns) ==")
    bins = [(0.0, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]
    pts = [(m["confidence"], m["position"] == r["gold"]) for r in recs for m in r["transcript"]["messages"]]
    ece, out["calibration"] = 0.0, []
    for lo, hi in bins:
        sel = [(c, ok) for c, ok in pts if lo <= c < hi]
        if not sel:
            continue
        conf = sum(c for c, _ in sel) / len(sel)
        right = sum(ok for _, ok in sel) / len(sel)
        ece += len(sel) / len(pts) * abs(conf - right)
        out["calibration"].append({"bin": f"{lo}-{min(hi, 1.0)}", "n": len(sel), "avg_conf": round(conf, 3), "accuracy": round(right, 3)})
        print(f"confidence {lo:.1f}-{min(hi, 1.0):.1f}: n={len(sel):4d}  says {conf:.0%}  actually right {right:.0%}")
    out["ece"] = round(ece, 4)
    print(f"ECE (average gap, lower is better): {ece:.3f}")

    (ROOT / "results" / "base_analysis.json").write_text(json.dumps(out, indent=2))
    print("\nSaved results/base_analysis.json")


if __name__ == "__main__":
    main()