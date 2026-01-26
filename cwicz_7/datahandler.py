import pandas as pd


def load_sms_spam_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        encoding="latin-1",
        usecols=[0, 1],
        header=0
    )
    df.columns = ["class", "message"]
    df["class"] = df["class"].astype(str).str.strip().str.lower()
    df["message"] = df["message"].astype(str)
    return df


def preprocess_texts(df: pd.DataFrame):
    texts = df["message"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip().tolist()
    labels = df["class"].tolist()
    return texts, labels
