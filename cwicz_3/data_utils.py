import pandas as pd
from typing import Optional
from sklearn.model_selection import train_test_split

TARGET = "cardio"

CONTINUOUS_COLS = ["age", "height", "weight", "ap_hi", "ap_lo"]

N_BINS = 5


def load_raw(path: str) -> pd.DataFrame:
    """
    Wczytanie surowego zbioru cardio z pliku CSV.
    Uwaga: oryginalny plik ma separator ';'.
    """
    return pd.read_csv(path, sep=";")


def discretize(df: pd.DataFrame) -> pd.DataFrame:
    """
    Przygotowanie danych:
    - usuwa kolumnę 'id' (nie jest cechą),
    - czyści outliery w kolumnach ciągłych (1%–99% quantile),
    - dyskretyzuje age, height, weight, ap_hi, ap_lo za pomocą pd.cut (pandas),
    - inne kolumny (dyskretne) zamienia na stringi (kategorie),
    - uzupełnia brakujące wartości kategorią 'MISSING'.
    """
    df = df.copy()

    if "id" in df.columns:
        df = df.drop(columns=["id"])

    for col in CONTINUOUS_COLS:
        if col not in df.columns:
            continue

        q1 = df[col].quantile(0.01)
        q99 = df[col].quantile(0.99)
        df[col] = df[col].clip(lower=q1, upper=q99)

        if df[col].nunique() <= 1:
            df[col] = "bin_0"
            continue

        df[col] = pd.cut(
            df[col],
            bins=N_BINS,
            duplicates="drop"
        ).astype(str)

    df = df.fillna("MISSING")

    for col in df.columns:
        if col == TARGET:
            continue
        df[col] = df[col].astype(str)

    return df


def split_train_val_test(
    df: pd.DataFrame,
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: Optional[int] = None,
):
    """
    Dzieli dane na zbiory: train, val, test.
    Zwraca: X_train, X_val, X_test, y_train, y_val, y_test
    """
    y = df[TARGET]
    X = df.drop(columns=[TARGET])

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=val_size,
        stratify=y_train_full,
        random_state=random_state,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def load_prepared(
    path: str,
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: Optional[int] = None,
):
    """
    - wczytuje cardio_train.csv,
    - przygotowuje dane (czyszczenie + dyskretyzacja),
    - dzieli na train/val/test (60/20/20).

    Zwraca: X_train, X_val, X_test, y_train, y_val, y_test
    """
    df_raw = load_raw(path)
    df_disc = discretize(df_raw)

    return split_train_val_test(
        df_disc,
        test_size=test_size,
        val_size=val_size,
        random_state=random_state,
    )
