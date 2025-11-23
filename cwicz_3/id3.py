from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional, Hashable, List

import numpy as np
import pandas as pd


@dataclass
class ID3Node:
    is_leaf: bool
    prediction: Optional[Hashable] = None
    feature_index: Optional[int] = None
    feature_name: Optional[str] = None
    children: Dict[Hashable, "ID3Node"] = None
    depth: int = 0
    majority_class: Optional[Hashable] = None


class DecisionTreeID3:
    def __init__(self, max_depth: Optional[int] = None):
        self.max_depth = max_depth
        self.root_: Optional[ID3Node] = None
        self.feature_names_: Optional[List[str]] = None
        self._X: Optional[np.ndarray] = None  # dane treningowe jako numpy (stringi)
        self._y: Optional[np.ndarray] = None  # etykiety jako numpy

    @staticmethod
    def _entropy(y: np.ndarray) -> float:
        """Entropia zbioru etykiet y (numpy 1D)."""
        if y.size == 0:
            return 0.0
        vals, counts = np.unique(y, return_counts=True)
        probs = counts.astype(float) / counts.sum()
        return float(-(probs * np.log2(probs + 1e-12)).sum())

    def _information_gain(self, sample_idx: np.ndarray, feature_idx: int) -> float:
        """
        IG(S, A) liczone dla podzbioru próbek sample_idx i cechy feature_idx.
        """
        y_subset = self._y[sample_idx]
        base_entropy = self._entropy(y_subset)

        x_values = self._X[sample_idx, feature_idx]
        uniq_vals, counts = np.unique(x_values, return_counts=True)

        weighted_entropy = 0.0
        n = sample_idx.size
        for v, c in zip(uniq_vals, counts):
            mask = (x_values == v)
            sub_idx = sample_idx[mask]
            weighted_entropy += (c / n) * self._entropy(self._y[sub_idx])

        return base_entropy - weighted_entropy

    @staticmethod
    def _majority_class(y: np.ndarray) -> Hashable:
        if y.size == 0:
            return None
        vals, counts = np.unique(y, return_counts=True)
        return vals[np.argmax(counts)]

    def _build_tree(
        self,
        sample_idx: np.ndarray,
        feature_idx: np.ndarray,
        depth: int
    ) -> ID3Node:
        """
        Rekurencyjna budowa drzewa.
        sample_idx – indeksy próbek używanych w tym węźle,
        feature_idx – indeksy cech, które jeszcze można użyć do podziału.
        """
        y_subset = self._y[sample_idx]
        majority = self._majority_class(y_subset)

        if np.unique(y_subset).size == 1:
            return ID3Node(
                is_leaf=True,
                prediction=y_subset[0],
                feature_index=None,
                feature_name=None,
                children={},
                depth=depth,
                majority_class=majority,
            )

        if feature_idx.size == 0:
            return ID3Node(
                is_leaf=True,
                prediction=majority,
                feature_index=None,
                feature_name=None,
                children={},
                depth=depth,
                majority_class=majority,
            )

        if self.max_depth is not None and depth >= self.max_depth:
            return ID3Node(
                is_leaf=True,
                prediction=majority,
                feature_index=None,
                feature_name=None,
                children={},
                depth=depth,
                majority_class=majority,
            )

        best_feat = None
        best_gain = -np.inf

        for f in feature_idx:
            gain = self._information_gain(sample_idx, int(f))
            if gain > best_gain:
                best_gain = gain
                best_feat = int(f)

        if best_feat is None:
            return ID3Node(
                is_leaf=True,
                prediction=majority,
                feature_index=None,
                feature_name=None,
                children={},
                depth=depth,
                majority_class=majority,
            )

        node = ID3Node(
            is_leaf=False,
            prediction=None,
            feature_index=best_feat,
            feature_name=self.feature_names_[best_feat],
            children={},
            depth=depth,
            majority_class=majority,
        )

        remaining_features = feature_idx[feature_idx != best_feat]

        x_values = self._X[sample_idx, best_feat]
        uniq_vals = np.unique(x_values)

        for v in uniq_vals:
            mask = (x_values == v)
            child_idx = sample_idx[mask]
            child = self._build_tree(child_idx, remaining_features, depth + 1)
            node.children[v] = child

        return node

    def fit(self, X: pd.DataFrame, y) -> "DecisionTreeID3":
        """
        Uczy drzewo ID3 na danych X (DataFrame) i etykietach y.
        """
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        if not isinstance(y, (pd.Series, np.ndarray)):
            y = pd.Series(y)

        self.feature_names_ = list(X.columns)

        X_str = X.astype(str)
        self._X = X_str.to_numpy()
        self._y = np.array(y)

        n_samples = self._y.shape[0]
        sample_idx = np.arange(n_samples, dtype=int)
        feature_idx = np.arange(self._X.shape[1], dtype=int)

        self.root_ = self._build_tree(sample_idx, feature_idx, depth=0)
        return self

    def _predict_row_array(self, row: np.ndarray) -> Hashable:
        """
        Predykcja dla jednej próbki w postaci numpy 1D (stringi).
        """
        node = self.root_
        while not node.is_leaf:
            idx = node.feature_index
            value = row[idx]
            child = node.children.get(value)
            if child is None:
                return node.majority_class
            node = child
        return node.prediction

    def _predict_one(self, row) -> Hashable:
        """
        Kompatybilna wersja dla pojedynczego wiersza:
        - row może być pd.Series (np. w RandomForest),
        - albo numpy/tablica.
        """
        if isinstance(row, pd.Series):
            arr = row.astype(str).to_numpy()
        else:
            arr = np.asarray(row).astype(str)
        return self._predict_row_array(arr)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Zwraca wektor predykcji dla próbek w X.
        """
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names_)
        else:
            X = X[self.feature_names_]

        X_str = X.astype(str).to_numpy()
        n_samples = X_str.shape[0]
        preds = np.empty(n_samples, dtype=object)
        for i in range(n_samples):
            preds[i] = self._predict_row_array(X_str[i])
        return preds

    def score(self, X: pd.DataFrame, y) -> float:
        """
        Accuracy na zbiorze (X, y).
        """
        if not isinstance(y, (pd.Series, np.ndarray)):
            y = pd.Series(y)
        y_true = np.array(y)
        y_pred = self.predict(X)
        return float((y_pred == y_true).mean())
