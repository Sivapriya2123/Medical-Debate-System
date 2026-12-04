"""Experiment #9: is debate better than asking ONE doctor several times and voting?

Uses the exact same evidence saved in the base run, so only the method changes.

Usage:
    python -m scripts.run_self_consistency --limit 5     # quick test
    python -m scripts.run_self_consistency
"""
import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv
load_dotenv()

from scipy.stats import binomtest
from tqdm import tqdm

from src.utils.config import load_config, ROOT
from src.debate.agents import create_llm, run_doctor_b_opening


def majority(answers):
    counts = Counter(a["position"] for a in answers)
    top = max(counts.values())
    tied = [p for p, c in counts.items() if c == top]
    if len(tied) == 1:
        return tied[0]
    # tie: pick the tied answer with the highest average confidence
    return max(tied, key=lambda p: sum(a["confidence"] for a in answers if a["position"] == p))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.7)
    args = parser.parse_args()

    cfg = load_config()
    recs = [json.loads(line) for line in (ROOT / "results" / "base_run.jsonl").open()]
    recs = recs[: args.limit] if args.limit else recs
    llm = create_llm(model=cfg["model"], temperature=args.temperature)

    def ask(rec):
        t = rec["transcript"]
        answers = []
        for _ in range(args.samples):
            try:
                answers.append(run_doctor_b_opening(llm, t["question"], t["evidence"], []))
            except Exception as e:
                print("call failed:", e)
        return {"id": rec["id"], "gold": rec["gold"], "debate_vote": rec["debate_vote"],
                "doctor_b_single": [m for m in t["messages"] if m["agent"] == "doctor_b"][0]["position"],
                "samples": [a["position"] for a in answers],
                "sc_vote": majority(answers) if answers else "maybe"}

    with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
        rows = list(tqdm(pool.map(ask, recs), total=len(recs), desc="questions"))

    out = ROOT / "results" / "self_consistency.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))

    gold = [r["gold"] for r in rows]
    def acc(key):
        return sum(r[key] == r["gold"] for r in rows) / len(rows)
    print(f"\nOn {len(rows)} questions:")
    print(f"  Doctor B once (temp 0):          {acc('doctor_b_single'):.1%}")
    print(f"  Doctor B x{args.samples} + vote (temp {args.temperature}): {acc('sc_vote'):.1%}")
    print(f"  2-doctor debate vote:            {acc('debate_vote'):.1%}")
    s_only = sum(r["sc_vote"] == g and r["debate_vote"] != g for r, g in zip(rows, gold))
    d_only = sum(r["debate_vote"] == g and r["sc_vote"] != g for r, g in zip(rows, gold))
    p = binomtest(s_only, s_only + d_only, 0.5).pvalue if s_only + d_only else 1.0
    print(f"  Self-consistency vs debate: sc-only right={s_only}, debate-only right={d_only}, McNemar p={p:.3f}")
    agree = sum(len(set(r["samples"])) == 1 for r in rows) / len(rows)
    print(f"  All {args.samples} samples agreed on {agree:.0%} of questions")


if __name__ == "__main__":
    main()