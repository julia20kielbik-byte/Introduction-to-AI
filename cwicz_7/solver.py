from dataclasses import dataclass
from typing import Dict, Any
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from model import NaiveBayesClassifier


@dataclass
class TrainConfig:
    test_size: float = 0.25
    random_state: int = 42
    alpha: float = 1.0


def train_and_evaluate(texts, labels, cfg: TrainConfig) -> Dict[str, Any]:
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=cfg.test_size, random_state=cfg.random_state, stratify=labels
    )

    clf = NaiveBayesClassifier(alpha=cfg.alpha).fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    rep = classification_report(y_test, y_pred, digits=4)
    cm = confusion_matrix(y_test, y_pred, labels=sorted(set(labels)))

    return {
        "accuracy": float(acc),
        "report": rep,
        "confusion_matrix": cm,
        "labels_order": sorted(set(labels)),
        "model": clf
    }
