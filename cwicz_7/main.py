import argparse
import os
from datahandler import load_sms_spam_csv, preprocess_texts
from solver import TrainConfig, train_and_evaluate


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, default="spam.csv")
    p.add_argument("--test_size", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=777)
    p.add_argument("--alpha", type=float, default=1.0)
    return p.parse_args()


def main():
    args = parse_args()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, args.data)

    df = load_sms_spam_csv(data_path)
    texts, labels = preprocess_texts(df)

    cfg = TrainConfig(
        test_size=args.test_size,
        random_state=args.seed,
        alpha=args.alpha
    )

    res = train_and_evaluate(texts, labels, cfg)

    print(f"Accuracy: {res['accuracy']:.6f}")
    print(res["report"])
    print("Confusion matrix (rows=true, cols=pred):")
    print("Labels order:", res["labels_order"])
    print(res["confusion_matrix"])


if __name__ == "__main__":
    main()
