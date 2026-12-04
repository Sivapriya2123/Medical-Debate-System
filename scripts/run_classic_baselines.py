import json
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from src.utils.config import ROOT
from src.utils.data_split import load_splits


def to_text(row):
    return row["question"] + " " + " ".join(row["context"]["contexts"])


def score(y_true, y_pred):
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
    }


def main():
    tune, test = load_splits()
    X_tune, y_tune = [to_text(r) for r in tune], tune["final_decision"]
    X_test, y_test = [to_text(r) for r in test], test["final_decision"]

    results = {}

    dummy = DummyClassifier(strategy="most_frequent").fit(X_tune, y_tune)
    results["majority_class"] = score(y_test, dummy.predict(X_test))

    vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english")
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(vec.fit_transform(X_tune), y_tune)
    results["tfidf_logreg"] = score(y_test, clf.predict(vec.transform(X_test)))

    out = ROOT / "results" / "classic_baselines.json"
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()