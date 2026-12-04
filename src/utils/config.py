from pathlib import Path
import yaml
from functools import lru_cache


ROOT = Path(__file__).resolve().parents[2]


def load_config():
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)
    

ROOT = Path(__file__).resolve().parents[2]


@lru_cache
def load_config():
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)