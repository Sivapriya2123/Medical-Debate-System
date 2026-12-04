"""Base run: no-evidence LLM, RAG LLM, and full 2-round debate on the test questions.

Usage:
    python -m scripts.run_base --limit 5      # quick test
    python -m scripts.run_base                # all test questions
    python -m scripts.run_base --split tune --limit 200 --debate-only --out tune_debates
Re-running continues where it stopped (finished questions are skipped).
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv
load_dotenv()

from datasets import concatenate_datasets
from tqdm import tqdm

from src.utils.config import load_config, ROOT
from src.utils.data_split import load_splits
from src.retrieval.chunk_documents import chunk_documents
from src.retrieval.create_embeddings import load_embedding_model, create_embeddings
from src.retrieval.vector_store import create_chroma_collection, store_documents
from src.retrieval.bm25_index import build_bm25_index
from src.retrieval.reranker import load_reranker
from src.retrieval.retrieve_evidence import retrieve_evidence_hybrid_reranked
from src.debate import run_debate
from src.debate.agents import create_llm, reset_token_usage, get_token_usage
from src.Judge.experiments import _run_baseline_no_retrieval, _run_baseline_rag, _majority_vote


def build_retriever(rows):
    documents = chunk_documents(rows)
    model = load_embedding_model()
    collection = create_chroma_collection("v2_corpus", str(ROOT / "chroma_store_v2run"))
    if collection.count() == 0:
        store_documents(collection, documents, embeddings=create_embeddings(model, documents))
    return documents, model, collection, build_bm25_index(documents), load_reranker()


#def run_one(row, evidence, llm, cfg):
#    q, gold = row["question"], row["final_decision"]
#    no_ev = _run_baseline_no_retrieval(q, evidence, gold, llm).predicted_answer
#    rag = _run_baseline_rag(q, evidence, gold, llm).predicted_answer
def run_one(row, evidence, llm, cfg, debate_only=False):
    q, gold = row["question"], row["final_decision"]
    no_ev = rag = None
    if not debate_only:
        no_ev = _run_baseline_no_retrieval(q, evidence, gold, llm).predicted_answer
        rag = _run_baseline_rag(q, evidence, gold, llm).predicted_answer
    t = run_debate(question=q, evidence=evidence, max_rounds=cfg["max_rounds"])
    vote = _majority_vote(
        t.doctor_a_final_position, t.doctor_b_final_position,
        t.doctor_a_final_confidence, t.doctor_b_final_confidence,
    )
    return {
        "id": str(row["pubid"]),
        "question": q,
        "gold": gold,
        "no_evidence": no_ev,
        "rag": rag,
        "debate_vote": vote,
        "evidence_ids": [e.get("id") for e in evidence],
        "transcript": t.model_dump(),
    }


def summarize(path):
    recs = [json.loads(line) for line in path.open()]
    print(f"\nResults on {len(recs)} questions:")
    for key in ("no_evidence", "rag", "debate_vote"):
        if recs[0].get(key) is None:
            continue
        acc = sum(r[key] == r["gold"] for r in recs) / len(recs)
        print(f"  {key:12s} accuracy = {acc:.1%}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default="base_run")
    parser.add_argument("--split", choices=["test", "tune"], default="test")
    parser.add_argument("--debate-only", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    tune, test = load_splits()
    documents, model, collection, bm25, reranker = build_retriever(concatenate_datasets([tune, test]))

    out = ROOT / "results" / f"{args.out}.jsonl"
    done = {json.loads(line)["id"] for line in out.open()} if out.exists() else set()
    #rows = list(test)[: args.limit] if args.limit else list(test)
    source = list(test) if args.split == "test" else list(tune)
    rows = source[: args.limit] if args.limit else source
    rows = [r for r in rows if str(r["pubid"]) not in done]
    print(f"{len(done)} already done, {len(rows)} to run")

    evidence = {
        str(r["pubid"]): retrieve_evidence_hybrid_reranked(
            collection, model, bm25, documents, reranker,
            query=r["question"], top_k=cfg["top_k"], candidate_k=15,
        )
        for r in tqdm(rows, desc="retrieval")
    }

    llm = create_llm(model=cfg["model"], temperature=cfg["temperature"])
    reset_token_usage()
    with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool, out.open("a") as f:
        futures = [pool.submit(run_one, r, evidence[str(r["pubid"])], llm, cfg, args.debate_only) for r in rows]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="questions"):
            try:
                rec = fut.result()
            except Exception as e:
                print("failed (will retry on next run):", e)
                continue
            f.write(json.dumps(rec) + "\n")
            f.flush()

    print("Debate token usage:", get_token_usage())
    summarize(out)


if __name__ == "__main__":
    main()