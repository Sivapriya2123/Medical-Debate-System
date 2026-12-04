"""GRPO-inspired judge prompt search on saved debates.

Stage 1 (score): try every judge prompt on the TUNE debates, rank by reward.
Stage 2 (test):  run only the best prompt once on the TEST debates.

Usage:
    python -m scripts.run_judge_search --stage score
    python -m scripts.run_judge_search --stage test
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv
load_dotenv()

from langchain_core.messages import SystemMessage, HumanMessage
from scipy.stats import binomtest
from sklearn.metrics import f1_score
from tqdm import tqdm

from src.utils.config import load_config, ROOT
from src.debate.models import DebateTranscript
from src.debate.agents import create_llm
from src.Judge.judge_agent import format_transcript_for_judge
from src.Judge.trust import compute_trust_score
from grpo.training.prompt_variants import get_all_variants
from grpo.training.judge_grpo import extract_prediction, compute_reward

LABELS = ["yes", "no", "maybe"]
SCORES_PATH = ROOT / "results" / "judge_scores.json"


def load(name):
    return [json.loads(line) for line in (ROOT / "results" / f"{name}.jsonl").open()]


def judge_input(rec, weights):
    t = DebateTranscript(**rec["transcript"])
    trust = compute_trust_score(t, weights=weights)
    return format_transcript_for_judge(t) + (
        f"\n\nTRUST SCORE: {trust.overall:.3f}\n"
        f"  Agent Agreement: {trust.agent_agreement:.2f}\n"
        f"  Reasoning Consistency: {trust.reasoning_consistency:.2f}\n"
        f"  Confidence Stability: {trust.confidence_stability:.2f}\n"
    )


def run_prompt(llm, prompt, inputs, workers):
    def ask(text):
        try:
            reply = llm.invoke([SystemMessage(content=prompt), HumanMessage(content=text)]).content
            return extract_prediction(reply)
        except Exception as e:
            print("call failed:", e)
            return "maybe"
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(ask, inputs))


def metrics(preds, gold):
    rewards = [compute_reward(p, g)["total"] for p, g in zip(preds, gold)]
    false_maybe = sum(p == "maybe" and g != "maybe" for p, g in zip(preds, gold))
    return {
        "accuracy": round(sum(p == g for p, g in zip(preds, gold)) / len(gold), 4),
        "macro_f1": round(f1_score(gold, preds, labels=LABELS, average="macro"), 4),
        "mean_reward": round(sum(rewards) / len(rewards), 4),
        "false_maybe_rate": round(false_maybe / len(gold), 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["score", "test"], required=True)
    parser.add_argument("--tune-file", default="tune_debates")
    parser.add_argument("--test-file", default="base_run")
    args = parser.parse_args()

    cfg = load_config()
    w = cfg["trust_weights"]
    weights = {"agreement": w["agreement"], "consistency": w["similarity"], "stability": w["stability"]}
    llm = create_llm(model=cfg["model"], temperature=cfg["temperature"])
    variants = get_all_variants()
    scores = json.loads(SCORES_PATH.read_text()) if SCORES_PATH.exists() else {}

    if args.stage == "score":
        recs = load(args.tune_file)
        gold = [r["gold"] for r in recs]
        inputs = [judge_input(r, weights) for r in tqdm(recs, desc="building judge inputs")]
        for name, prompt in variants.items():
            if name in scores:
                print(f"skip {name} (already scored)")
                continue
            preds = run_prompt(llm, prompt, inputs, cfg["workers"])
            scores[name] = metrics(preds, gold)
            SCORES_PATH.write_text(json.dumps(scores, indent=2))
            print(f"{name:18s} {scores[name]}")
        print("\nRanking by mean reward:")
        for name, m in sorted(scores.items(), key=lambda kv: -kv[1]["mean_reward"]):
            print(f"  {name:18s} reward={m['mean_reward']:.3f}  acc={m['accuracy']:.1%}  false_maybe={m['false_maybe_rate']:.1%}")

    else:
        best = max(scores, key=lambda n: scores[n]["mean_reward"])
        recs = load(args.test_file)
        gold = [r["gold"] for r in recs]
        inputs = [judge_input(r, weights) for r in tqdm(recs, desc="building judge inputs")]
        preds = run_prompt(llm, variants[best], inputs, cfg["workers"])
        result = {"best_prompt": best, "judge": metrics(preds, gold)}
        for base in ("rag", "debate_vote"):
            other = [r[base] for r in recs]
            j_only = sum(p == g and o != g for p, o, g in zip(preds, other, gold))
            o_only = sum(o == g and p != g for p, o, g in zip(preds, other, gold))
            pval = binomtest(j_only, j_only + o_only, 0.5).pvalue if j_only + o_only else 1.0
            result[f"vs_{base}"] = {"judge_only_right": j_only, f"{base}_only_right": o_only, "mcnemar_p": round(pval, 4)}
        (ROOT / "results" / "judge_test.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()