"""Gráficos e tabelas para o relatório."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt  # o backend NÃO é fixado aqui: em notebook
                                # precisa ser o inline, para os gráficos aparecerem
import numpy as np
import pandas as pd

import qsar as Q

DATASET_LABELS = {"bace_c": "BACE_C", "bbbp": "BBBP", "toxicidade": "Toxicidade"}
CLASS_LABELS = {
    "bace_c": ["não inibidor", "inibidor"],
    "bbbp": ["não penetra BHE", "penetra BHE"],
    "toxicidade": ["não tóxico", "tóxico"],
}


def plot_history(history, title, path=None, ax=None):
    """Curvas de acurácia e loss por época (treino vs. validação)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ep = np.arange(1, len(history["loss"]) + 1)
    axes[0].plot(ep, history["accuracy"], label="treino")
    axes[0].plot(ep, history["val_accuracy"], label="validação")
    axes[0].set_xlabel("época"); axes[0].set_ylabel("acurácia")
    axes[0].set_title(f"{title} — acurácia"); axes[0].legend(); axes[0].grid(alpha=.3)
    axes[1].plot(ep, history["loss"], label="treino")
    axes[1].plot(ep, history["val_loss"], label="validação")
    axes[1].set_xlabel("época"); axes[1].set_ylabel("loss")
    axes[1].set_title(f"{title} — loss"); axes[1].legend(); axes[1].grid(alpha=.3)
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130, bbox_inches="tight")
    return fig


def plot_confusion(cm, class_names, title, path=None):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], class_names, rotation=15)
    ax.set_yticks([0, 1], class_names)
    ax.set_xlabel("predito"); ax.set_ylabel("real"); ax.set_title(title)
    total = cm.sum()
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({cm[i, j]/total:.1%})", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=.046)
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130, bbox_inches="tight")
    return fig


def plot_roc(y_true, proba, title, path=None):
    from sklearn.metrics import roc_curve, roc_auc_score
    y = np.asarray(y_true).reshape(-1)
    fpr, tpr, _ = roc_curve(y, proba)
    auc = roc_auc_score(y, proba)
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title(title)
    ax.legend(loc="lower right"); ax.grid(alpha=.3)
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130, bbox_inches="tight")
    return fig


def results_table(results: dict, key="metrics_tta") -> pd.DataFrame:
    """results: {(dataset, abordagem): dict do JSON}."""
    rows = []
    for (ds, approach), r in results.items():
        m = r[key]
        rows.append({
            "Dataset": DATASET_LABELS.get(ds, ds),
            "Modelo": approach,
            "Acc. treino": m["train"]["accuracy"],
            "Acc. validação": m["val"]["accuracy"],
            "Acc. teste": m["test"]["accuracy"],
            "AUC-ROC (teste)": m["test"]["auc"],
            "Acc. balanceada (teste)": m["test"]["balanced_accuracy"],
            "Tempo médio/época (s)": r["mean_epoch_time_s"],
            "Tempo total (s)": r["total_train_time_s"],
            "Parâmetros": r["n_params"],
        })
    return pd.DataFrame(rows)


def load_result(dataset, name):
    p = Q.ROOT / "exp" / dataset / f"{name}.json"
    with open(p) as f:
        return json.load(f)


def sweep_df(dataset):
    p = Q.ROOT / "exp" / dataset / "sweep.jsonl"
    if not p.exists():
        return pd.DataFrame()
    return pd.DataFrame([json.loads(l) for l in open(p)])
