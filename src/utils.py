import random

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(cpu=False):
    return torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")


@torch.no_grad()
def predict_logits(model, loader, device):
    """Logits for every batch of a loader whose batches start with (input_ids, attention_mask)."""
    model.eval()
    out = [model(ids.to(device), mask.to(device)).float().cpu() for ids, mask, *_ in loader]
    return torch.cat(out)


def save_checkpoint(path, model, labels, args):
    torch.save({"state_dict": model.state_dict(), "labels": labels, "args": vars(args)}, path)


def load_checkpoint(path, device):
    from .model import KoBERTClassifier

    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = KoBERTClassifier(len(ckpt["labels"]), ckpt["args"]["dropout"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt["labels"], ckpt["args"]
