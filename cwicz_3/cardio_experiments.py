import os
import pandas as pd

from data_utils import load_prepared
from id3 import DecisionTreeID3
from random_forest import RandomForestID3


DATA_PATH = os.path.join(os.path.dirname(__file__), "cardio_train.csv")


def run_id3_experiments():
    print("=== EKSPERYMENTY: ID3 ===")

    # random_state=None -> niedeterministyczny podział
    X_train, X_val, X_test, y_train, y_val, y_test = load_prepared(
        DATA_PATH,
        random_state=None,
    )

    depths = [1, 2, 3, 4, 5, 6, 7, 8, None]

    best_depth = None
    best_val_acc = -1.0

    for d in depths:
        clf = DecisionTreeID3(max_depth=d)
        clf.fit(X_train, y_train)

        train_acc = clf.score(X_train, y_train)
        val_acc = clf.score(X_val, y_val)

        print(f"max_depth={d}, train_acc={train_acc:.4f}, val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_depth = d

    print(f"\nNajlepsze drzewo: max_depth={best_depth}, val_acc={best_val_acc:.4f}")

    X_train_full = pd.concat([X_train, X_val], axis=0)
    y_train_full = pd.concat([y_train, y_val], axis=0)

    final_clf = DecisionTreeID3(max_depth=best_depth)
    final_clf.fit(X_train_full, y_train_full)

    test_acc = final_clf.score(X_test, y_test)
    print(f"Test accuracy (ID3, best depth): {test_acc:.4f}")

    return best_depth


def run_random_forest_experiments(best_depth=None):
    print("\n=== EKSPERYMENTY: RANDOM FOREST ID3 ===")

    X_train, X_val, X_test, y_train, y_val, y_test = load_prepared(
        DATA_PATH,
        random_state=None,
    )

    n_trees_list = [1, 3, 5, 10, 20, 30]
    best_n = None
    best_val_acc = -1.0

    for n in n_trees_list:
        forest = RandomForestID3(
            n_trees=n,
            max_depth=best_depth,
            max_features="sqrt",
            random_state=None,
        )
        forest.fit(X_train, y_train)

        train_acc = forest.score(X_train, y_train)
        val_acc = forest.score(X_val, y_val)

        print(f"n_trees={n}, train_acc={train_acc:.4f}, val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_n = n

    print(f"\nNajlepszy las: n_trees={best_n}, val_acc={best_val_acc:.4f}")

    X_train_full = pd.concat([X_train, X_val], axis=0)
    y_train_full = pd.concat([y_train, y_val], axis=0)

    best_forest = RandomForestID3(
        n_trees=best_n,
        max_depth=best_depth,
        max_features="sqrt",
        random_state=None,
    )
    best_forest.fit(X_train_full, y_train_full)

    test_acc = best_forest.score(X_test, y_test)
    print(f"Test accuracy (RandomForest, best n_trees): {test_acc:.4f}")
