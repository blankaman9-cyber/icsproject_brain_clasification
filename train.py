import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.optim as optim
import numpy as np
import random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, f1_score

import config
from utils.data_utils  import get_dataloaders
from utils.loss        import build_loss
from models.mobilenet  import build_model, unfreeze_last_blocks
from utils.trainer     import run_phase, load_best

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def plot_curves(h1, h2):
    tl = h1["train_loss"] + h2["train_loss"]
    vl = h1["val_loss"]   + h2["val_loss"]
    ta = h1["train_acc"]  + h2["train_acc"]
    va = h1["val_acc"]    + h2["val_acc"]
    ep = range(1, len(tl) + 1)
    split = len(h1["train_loss"]) + 0.5

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(ep, tl, label="train"); ax1.plot(ep, vl, label="val")
    ax1.axvline(split, color="gray", ls="--", lw=1)
    ax1.set_title("Loss"); ax1.set_xlabel("Epoch"); ax1.legend(); ax1.grid(alpha=.3)

    ax2.plot(ep, ta, label="train"); ax2.plot(ep, va, label="val")
    ax2.axvline(split, color="gray", ls="--", lw=1)
    ax2.set_title("Accuracy"); ax2.set_xlabel("Epoch")
    ax2.set_ylim(0, 1); ax2.legend(); ax2.grid(alpha=.3)

    plt.suptitle("Training Curves — Brain Tumor Classifier", fontsize=13)
    plt.tight_layout()
    out = config.OUTPUT_DIR / "training_curves.png"
    plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved → {out}")


def plot_cm(preds, labels):
    cm      = confusion_matrix(labels, preds)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, data, title, fmt in [
        (axes[0], cm,      "Counts",     "d"),
        (axes[1], cm_norm, "Normalised", ".2f"),
    ]:
        sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues",
                    xticklabels=config.CLASS_NAMES,
                    yticklabels=config.CLASS_NAMES, ax=ax, linewidths=.5)
        ax.set_title(f"Confusion Matrix — {title}")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.tick_params(axis="x", rotation=30)

    plt.suptitle("Brain Tumor MRI — Confusion Matrix", fontsize=13)
    plt.tight_layout()
    out = config.OUTPUT_DIR / "confusion_matrix.png"
    plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved → {out}")

@torch.no_grad()
def final_eval(model, loader):
    model.eval()
    all_preds, all_labels = [], []

    for images, labels in loader:
        images = images.to(config.DEVICE, non_blocking=True)
        preds  = model(images).argmax(1).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(labels.numpy())

    return np.concatenate(all_preds), np.concatenate(all_labels)

def main():
    set_seed(config.RANDOM_SEED)
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*45}")
    print(f"  Brain Tumor MRI Classifier")
    print(f"  Device : {config.DEVICE.upper()}")
    print(f"{'='*45}")

    train_loader, val_loader, test_loader, class_weights = get_dataloaders()

    print("\nBuilding MobileNetV2...")
    model = build_model()

    criterion = build_loss(class_weights)

    opt1 = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.PHASE1_LR, weight_decay=config.WEIGHT_DECAY
    )
    sch1 = optim.lr_scheduler.ReduceLROnPlateau(opt1, patience=2, factor=0.5)
    ckpt1 = config.CHECKPOINT_DIR / "phase1_best.pth"

    h1 = run_phase("Phase 1 — head only", model, train_loader, val_loader,
                   criterion, opt1, sch1, config.PHASE1_EPOCHS, ckpt1)

    model = load_best(model, ckpt1)
    model = unfreeze_last_blocks(model)

    backbone_params = [p for p in model.features.parameters() if p.requires_grad]
    head_params     = list(model.classifier.parameters())

    opt2 = optim.Adam([
        {"params": backbone_params, "lr": config.PHASE2_LR},
        {"params": head_params,     "lr": config.PHASE2_LR * 5},
    ], weight_decay=config.WEIGHT_DECAY)
    sch2 = optim.lr_scheduler.ReduceLROnPlateau(opt2, patience=3, factor=0.5)
    ckpt2 = config.CHECKPOINT_DIR / "phase2_best.pth"

    h2 = run_phase("Phase 2 — fine-tune", model, train_loader, val_loader,
                   criterion, opt2, sch2, config.PHASE2_EPOCHS, ckpt2)

    model = load_best(model, ckpt2)
    preds, labels = final_eval(model, test_loader)

    print(f"\n{'='*45}")
    print("  Test Set Results")
    print(f"{'='*45}")
    print(classification_report(labels, preds,
                                 target_names=config.CLASS_NAMES, digits=4))
    macro_f1 = f1_score(labels, preds, average="macro")
    print(f"  ★ Macro F1: {macro_f1:.4f}")
    print(f"{'='*45}\n")
    print("Saving plots...")
    plot_curves(h1, h2)
    plot_cm(preds, labels)

    print(f"\n  Done. Best model → {ckpt2}")
    print(f"  Plots  → {config.OUTPUT_DIR}\n")


if __name__ == "__main__":
    main()
