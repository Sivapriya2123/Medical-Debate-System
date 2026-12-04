import json
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from src.utils.config import load_config, ROOT

SPLIT_PATH = ROOT / "results" / "splits.json"


def load_splits():
    """Return (tune_rows, test_rows). The split is made once and saved, so every script uses the same one."""
    cfg = load_config()
    ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train", cache_dir=str(ROOT / "data"))
    rows = ds.select(range(cfg["n_rows"]))

    if SPLIT_PATH.exists():
        ids = json.loads(SPLIT_PATH.read_text())
    else:
        tune_idx, test_idx = train_test_split(
            list(range(len(rows))),
            train_size=cfg["tune_frac"],
            stratify=rows["final_decision"],
            random_state=cfg["seed"],
        )
        ids = {"tune": sorted(tune_idx), "test": sorted(test_idx)}
        SPLIT_PATH.parent.mkdir(exist_ok=True)
        SPLIT_PATH.write_text(json.dumps(ids))

    return rows.select(ids["tune"]), rows.select(ids["test"])