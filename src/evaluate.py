"""Test analysis: confusion matrix + misclassified samples."""
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


@torch.no_grad()
def predict_all(model, loader):
    model.eval()
    preds, trues = [], []
    for imgs, labels in loader:
        preds.append(model(imgs).argmax(1))
        trues.append(labels)
    return torch.cat(preds), torch.cat(trues)


def plot_confusion(preds, trues, classes):
    k = len(classes)
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(trues.tolist(), preds.tolist()):
        cm[t, p] += 1

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(k), classes, rotation=90)
    ax.set_yticks(range(k), classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(k):
        for j in range(k):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout()
    plt.show()
    return cm


def show_mistakes(loader, preds, trues, classes, n=8):
    wrong = (preds != trues).nonzero().flatten()[:n]
    samples = loader.dataset.samples   # shuffle=False یعنی ترتیب حفظ شده
    fig, axes = plt.subplots(1, n, figsize=(16, 3))
    for ax, idx in zip(axes, wrong):
        path, _ = samples[idx]
        with Image.open(path) as im:
            ax.imshow(im.convert("L"), cmap="gray")
        ax.set_title(f"true: {classes[trues[idx]]}\npred: {classes[preds[idx]]}", fontsize=7)
        ax.axis("off")
    plt.tight_layout()
    plt.show()