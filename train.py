"""Fine-tune KoBERT to classify Kmong IT services into subcategories (80/20 stratified train/test split)."""
import argparse
import json
import os

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

from src.data import load_labeled, load_tokenizer, make_dataset
from src.model import KoBERTClassifier
from src.utils import get_device, predict_logits, save_checkpoint, set_seed


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/kmong_subcategory_it.csv")
    p.add_argument("--output_dir", default="outputs")
    p.add_argument("--max_len", type=int, default=64)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=32)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


def evaluate(model, loader, y_true, device):
    pred = predict_logits(model, loader, device).argmax(1).numpy()
    return {"acc": accuracy_score(y_true, pred), "macro_f1": f1_score(y_true, pred, average="macro", zero_division=0)}


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.cpu)
    os.makedirs(args.output_dir, exist_ok=True)

    texts, y, labels = load_labeled(args.data)
    x_tr, x_te, y_tr, y_te = train_test_split(texts, y, test_size=args.test_size, stratify=y, random_state=args.seed)
    tokenizer = load_tokenizer()
    train_loader = DataLoader(make_dataset(tokenizer, x_tr, y_tr, args.max_len), batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(make_dataset(tokenizer, x_te, y_te, args.max_len), batch_size=args.batch_size)
    print(f"train {len(y_tr)}, test {len(y_te)}, classes {len(labels)}, device {device}")

    model = KoBERTClassifier(len(labels), args.dropout).to(device)
    # no weight decay on biases and LayerNorm weights (the 1-D parameters)
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": [p for p in params if p.ndim > 1], "weight_decay": args.weight_decay},
              {"params": [p for p in params if p.ndim == 1], "weight_decay": 0.0}]
    optimizer = torch.optim.AdamW(groups, lr=args.lr, eps=1e-6)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * args.warmup_ratio), total_steps)
    loss_fn = nn.CrossEntropyLoss()

    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = correct = 0
        for ids, mask, label in tqdm(train_loader, desc=f"epoch {epoch}", leave=False):
            ids, mask, label = ids.to(device), mask.to(device), label.to(device)
            out = model(ids, mask)
            loss = loss_fn(out, label)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * len(label)
            correct += (out.argmax(1) == label).sum().item()
        test = evaluate(model, test_loader, y_te, device)
        history.append({"epoch": epoch, "train_loss": loss_sum / len(y_tr), "train_acc": correct / len(y_tr),
                        "test_acc": test["acc"], "test_macro_f1": test["macro_f1"]})
        print(" | ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in history[-1].items()))

    pd.DataFrame(history).to_csv(os.path.join(args.output_dir, "history.csv"), index=False)
    with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
        json.dump(test, f, indent=2)
    save_checkpoint(os.path.join(args.output_dir, "model.pt"), model, labels, args)
    print(f"saved to {args.output_dir}/ (model.pt, history.csv, metrics.json)")


if __name__ == "__main__":
    main()
