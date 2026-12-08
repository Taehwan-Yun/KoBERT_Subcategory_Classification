"""Predict the subcategory of each service title with a model trained by train.py."""
import argparse
import os

import pandas as pd
from torch.utils.data import DataLoader, TensorDataset

from src.data import TEXT_COL, encode, load_tokenizer
from src.utils import get_device, load_checkpoint, predict_logits


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="outputs/model.pt")
    p.add_argument("--input", default="data/Service_Data.csv", help="CSV with a 서비스명 column")
    p.add_argument("--output", default="outputs/Service_Data_subcat.csv")
    p.add_argument("--text", nargs="+", help="predict these titles instead of --input")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


def predict(texts, model, tokenizer, labels, max_len, device, batch_size=128):
    """Service titles -> predicted subcategory names."""
    loader = DataLoader(TensorDataset(*encode(tokenizer, texts, max_len)), batch_size=batch_size)
    return [labels[i] for i in predict_logits(model, loader, device).argmax(1).tolist()]


def main():
    args = parse_args()
    device = get_device(args.cpu)
    model, labels, train_args = load_checkpoint(args.checkpoint, device)
    tokenizer = load_tokenizer()
    run = lambda texts: predict(texts, model, tokenizer, labels, train_args["max_len"], device, args.batch_size)

    if args.text:
        for text, label in zip(args.text, run(args.text)):
            print(f"{label}\t{text}")
        return

    df = pd.read_csv(args.input).dropna(subset=[TEXT_COL])
    df["세부분류"] = run(df[TEXT_COL].tolist())
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    df.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(df["세부분류"].value_counts().to_string())
    print(f"saved to {args.output}")


if __name__ == "__main__":
    main()
