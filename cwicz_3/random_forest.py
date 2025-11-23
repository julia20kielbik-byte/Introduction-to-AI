from typing import List, Union, Optional, Hashable

import numpy as np
import pandas as pd

from id3 import DecisionTreeID3


class RandomForestID3:
    def __init__(
        self,
        n_trees: int = 10,
        max_depth: Optional[int] = None,
        max_features: Union[str, int, None] = "sqrt",
        random_state: Optional[int] = None,
    ):

        self.n_trees = n_trees
        self.max_depth = max_depth
        self.max_features = max_features

        if random_state is None:
            self.rng = np.random.RandomState()
        else:
            self.rng = np.random.RandomState(random_state)

        self.trees: List[DecisionTreeID3] = []
        self.feature_sets: List[List[str]] = []

    def _choose_features(self, features: List[str]) -> List[str]:
        n = len(features)
        if self.max_features == "sqrt":
            m = max(1, int(np.sqrt(n)))
        elif isinstance(self.max_features, int):
            m = min(n, self.max_features)
        elif self.max_features is None:
            m = n
        else:
            raise ValueError("max_features musi być None, 'sqrt' lub int")
        return list(self.rng.choice(features, size=m, replace=False))

    def fit(self, X: pd.DataFrame, y: pd.Series):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X musi być pandas.DataFrame")
        if not isinstance(y, pd.Series):
            y = pd.Series(y)

        self.trees = []
        self.feature_sets = []

        n_samples = X.shape[0]
        all_features = list(X.columns)

        for _ in range(self.n_trees):
            # bootstrap po próbkach
            idx = self.rng.randint(0, n_samples, size=n_samples)
            Xb = X.iloc[idx].reset_index(drop=True)
            yb = y.iloc[idx].reset_index(drop=True)

            # losujemy cechy
            feat_subset = self._choose_features(all_features)
            Xb_sub = Xb[feat_subset]

            tree = DecisionTreeID3(max_depth=self.max_depth)
            tree.fit(Xb_sub, yb)

            self.trees.append(tree)
            self.feature_sets.append(feat_subset)

        return self

    def _predict_one(self, row: pd.Series) -> Hashable:
        votes = []
        for tree, feats in zip(self.trees, self.feature_sets):
            pred = tree._predict_one(row[feats])
            votes.append(pred)
        values, counts = np.unique(votes, return_counts=True)
        return values[np.argmax(counts)]

    def predict(self, X: pd.DataFrame):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X musi być pandas.DataFrame")
        return np.array([self._predict_one(r) for _, r in X.iterrows()])

    def score(self, X: pd.DataFrame, y: pd.Series) -> float:
        if not isinstance(y, pd.Series):
            y = pd.Series(y)
        y_pred = self.predict(X)
        return float((y_pred == y.to_numpy()).mean())
