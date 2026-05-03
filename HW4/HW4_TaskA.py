"""
HW4 — Ag/Bio Task A
Experiment ConvNeXt-tiny on the AgML 'rangeland_weeds_australia' dataset (no training).

Outputs (./output/):
  - metrics.json            (loss, top-1 acc, top-5 acc, per-class acc)
  - confusion_matrix.png
  - correct_examples.png    (sample of correctly classified test images)
  - incorrect_examples.png  (sample of incorrectly classified test images)

"""

from __future__ import annotations
import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import torchvision
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
import agml


# Seed
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# Data Processing
class WeedsTorchDataset(torch.utils.data.Dataset):
    def __init__(self, agml_dataset, split_indices, transform, label_to_index):
        self.dataset = agml_dataset
        self.indices = np.array(split_indices)
        self.transform = transform
        self.label_to_index = dict(label_to_index)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        img, label = self.dataset[int(self.indices[idx])]
        if isinstance(img, np.ndarray):
            from PIL import Image
            img = Image.fromarray(img)
        x = self.transform(img)
        return x, self.label_to_index[int(label)]


def build_loaders(batch_size: int, num_workers: int, seed: int):
    loader = agml.data.AgMLDataLoader("rangeland_weeds_australia")
    try:
        loader.batch(None)
    except Exception:
        pass
    # ImageNet pretrained ConvNeXt-tiny weights
    weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
    preprocess = weights.transforms() 

    class_names = list(loader.classes) if hasattr(loader, "classes") else \
        ["chinee_apple", "lantana", "negative", "parkinsonia", "parthenium",
         "prickly_acacia", "rubber_vine", "siam_weed", "snake_weed"]

    # Verify label indexing 
    indices = np.arange(len(loader))
    raw_labels = np.array([int(loader[i][1]) for i in indices])
    raw_unique = np.array(sorted(np.unique(raw_labels)))
    expected_labels = np.arange(len(class_names))

    if len(raw_unique) != len(class_names):
        print(f"Found {len(raw_unique)} unique labels {raw_unique.tolist()}, but found {len(class_names)} class names {class_names}.")

    if np.array_equal(raw_unique, expected_labels):
        label_to_index = {int(label): int(label) for label in raw_unique}
    else:
        label_to_index = {
            int(raw_label): class_idx
            for class_idx, raw_label in enumerate(raw_unique)
        }


    for raw_label in raw_unique:
        class_idx = label_to_index[int(raw_label)]

    labels = np.array([label_to_index[int(label)] for label in raw_labels])

    # Balanced test subset: 200 samples per class.
    rng = np.random.default_rng(seed)
    samples_per_class = 200
    test_indices = []
    for class_idx, class_name in enumerate(class_names):
        class_indices = indices[labels == class_idx]
        if len(class_indices) < samples_per_class:
            print(f"Class {class_name} has only {len(class_indices)} samples; using all of them.")
            chosen = class_indices
        else:
            chosen = rng.choice(class_indices, size=samples_per_class, replace=False)
        test_indices.extend(chosen.tolist())

    test_indices = np.array(test_indices)
    rng.shuffle(test_indices)
    print(f"Test split class counts (seeded balanced subset, target={samples_per_class} per class)")

    test_torch = WeedsTorchDataset(loader, test_indices, preprocess, label_to_index)

    g = torch.Generator().manual_seed(seed)
    test_loader = DataLoader(
        test_torch,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=g,
    )

    # ImageNet normalization.
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    return test_loader, class_names, mean, std


# ConvNeXt_tiny Model
def build_model(num_classes: int, device: torch.device) -> nn.Module:
    weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
    model = convnext_tiny(weights=weights)
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(in_features, num_classes)
    model.to(device)
    model.eval()
    return model


# Evaluation
@torch.no_grad()
def evaluate(model, loader, device, num_classes):
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    total_n = 0
    correct_top1 = 0
    correct_top5 = 0
    all_preds, all_labels = [], []
    correct_idx, incorrect_idx = [], []
    keep_correct, keep_incorrect = 9, 9

    for batch_idx, (x, y) in enumerate(loader):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item()
        total_n += y.size(0)

        # top-1
        pred = logits.argmax(dim=1)
        correct_mask = pred.eq(y)
        correct_top1 += correct_mask.sum().item()

        # top-5
        k = min(5, num_classes)
        _, topk = logits.topk(k, dim=1)
        correct_top5 += topk.eq(y.unsqueeze(1)).any(dim=1).sum().item()

        all_preds.append(pred.cpu().numpy())
        all_labels.append(y.cpu().numpy())

        for i in range(x.size(0)):
            if correct_mask[i] and len(correct_idx) < keep_correct:
                correct_idx.append((x[i].detach().cpu(), int(y[i]), int(pred[i])))
            elif (not correct_mask[i]) and len(incorrect_idx) < keep_incorrect:
                incorrect_idx.append((x[i].detach().cpu(), int(y[i]), int(pred[i])))

        if (batch_idx + 1) % 20 == 0:
            print(f"batch {batch_idx+1}/{len(loader)}; running acc = {correct_top1/total_n:.4f}")

    avg_loss = total_loss / max(total_n, 1)
    top1_acc = correct_top1 / max(total_n, 1)
    top5_acc = correct_top5 / max(total_n, 1)

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    return {
        "loss": avg_loss,
        "top1_acc": top1_acc,
        "top5_acc": top5_acc,
        "n": total_n,
        "preds": all_preds,
        "labels": all_labels,
        "correct_examples": correct_idx,
        "incorrect_examples": incorrect_idx,
    }

# Plot Confusion Matrix
def plot_confusion(cm: np.ndarray, class_names, out_path: Path):
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                cbar=True, ax=ax)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)

def denorm(x: torch.Tensor, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    img = x.numpy().transpose(1, 2, 0)
    img = img * std + mean
    img = np.clip(img, 0.0, 1.0)
    return (img * 255).astype(np.uint8)

# Plot correct-incorrect samples
def plot_examples(examples, class_names, mean, std, out_path: Path, title: str):
    n = len(examples)
    if n == 0:
        return
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.4))
    axes = np.array(axes).reshape(-1)
    for i, (img, true_lbl, pred_lbl) in enumerate(examples):
        axes[i].imshow(denorm(img, mean, std))
        axes[i].set_title(f"T: {class_names[true_lbl]}\nP: {class_names[pred_lbl]}",
                          fontsize=9)
        axes[i].axis("off")
    for j in range(n, rows * cols):
        axes[j].axis("off")
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)

# Main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default="./taskA_output")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    test_loader, class_names, mean, std = build_loaders(args.batch_size, args.num_workers, args.seed)
    num_classes = len(class_names)
    model = build_model(num_classes=num_classes, device=device)

    results = evaluate(model, test_loader, device, num_classes)

    # Confusion matrix + per-class accuracy.
    cm = confusion_matrix(results["labels"], results["preds"],
                          labels=list(range(num_classes)))
    per_class_acc = cm.diagonal() / cm.sum(axis=1).clip(min=1)
    plot_confusion(cm, class_names, out_dir / "confusion_matrix.png")
    plot_examples(results["correct_examples"], class_names, mean, std,
                  out_dir / "correct_examples.png",
                  "Correctly classified (T=true, P=pred)")
    plot_examples(results["incorrect_examples"], class_names, mean, std,
                  out_dir / "incorrect_examples.png",
                  "Misclassified (T=true, P=pred)")

    metrics = {
        "model": "convnext_tiny (ImageNet-1k pretrained)",
        "dataset": "rangeland_weeds_australia",
        "num_classes": num_classes,
        "class_names": class_names,
        "test_size": int(results["n"]),
        "test_loss": float(results["loss"]),
        "test_top1_acc": float(results["top1_acc"]),
        "test_top5_acc": float(results["top5_acc"]),
        "per_class_top1_acc": {c: float(a) for c, a in zip(class_names, per_class_acc)},
    }
    with open(out_dir / "result.json", "w") as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()
