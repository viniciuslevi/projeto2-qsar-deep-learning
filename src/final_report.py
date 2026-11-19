"""Monta a tabela comparativa final e as figuras do relatório.

Roda na CPU (não disputa a GPU com treinos em andamento).
Usa os resultados já salvos: histórico, probabilidades e tempos de cada execução.
"""

from __future__ import annotations

import json
import os
import statistics as st
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import qsar as Q
import report as R

DATASETS = ["bace_c", "bbbp", "toxicidade"]
TRIVIAL = {"bace_c": 78 / 133, "bbbp": 161 / 200, "toxicidade": 69 / 103}


def carregar(ds, nome):
    return json.load(open(Q.ROOT / "exp" / ds / f"{nome}.json"))


def carregar_notebook(ds):
    """Resultados gravados pelo notebook do dataset, se já tiver sido executado."""
    p = Q.ROOT / "results" / f"notebook_{ds}.json"
    return json.load(open(p)) if p.exists() else None


def main():
    best = json.load(open(Q.ROOT / "results" / "best_configs.json"))
    figdir = Q.ROOT / "results" / "figuras"
    figdir.mkdir(parents=True, exist_ok=True)

    linhas = []
    for ds in DATASETS:
        rotulo = R.DATASET_LABELS[ds]
        nomes = best[ds]["origem"]
        rows = [json.loads(l) for l in open(Q.ROOT / "exp" / ds / "sweep.jsonl")]
        sementes = [r["test_acc"] for r in rows if r["name"].startswith("seed")]

        dados = Q.load_dataset(ds)           # rótulos para ROC/matriz (vem do cache)
        y_test = dados["test"][1]

        nb = carregar_notebook(ds)
        for abordagem, chave in [("Baseline (CNN do zero)", "baseline"),
                                 ("Fine-tuning", "finetune")]:
            if nb is not None:
                # a tabela final reporta exatamente os modelos treinados nos notebooks
                r = dict(nb[chave])
                m = r["metrics"]
                m = dict(m)
                m["_probs"] = {"test": r["probs_test"]}
                origem = f"notebook ({nomes[chave]})"
            else:
                r = carregar(ds, nomes[chave])
                m = r["metrics_tta"]
                origem = nomes[chave]
            linhas.append({
                "Dataset": rotulo, "Modelo": abordagem,
                "Configuração": origem,
                "Acurácia treino": m["train"]["accuracy"],
                "Acurácia validação": m["val"]["accuracy"],
                "Acurácia teste": m["test"]["accuracy"],
                "AUC-ROC (teste)": m["test"]["auc"],
                "Acurácia balanceada (teste)": m["test"]["balanced_accuracy"],
                "Classe majoritária (teste)": TRIVIAL[ds],
                "Tempo médio/época (s)": r["mean_epoch_time_s"],
                "Tempo total (s)": r["total_train_time_s"],
                "Épocas": len(r["epoch_times"]),
                "Parâmetros": r["n_params"],
            })

            tag = f"{ds}_{chave}"
            if r.get("history", {}).get("loss"):
                R.plot_history(r["history"], f"{rotulo} — {abordagem}",
                               figdir / f"curvas_{tag}.png")
                plt.close("all")
            R.plot_confusion(m["test"]["confusion_matrix"], R.CLASS_LABELS[ds],
                             f"{rotulo} — {abordagem} (teste)",
                             figdir / f"confusao_{tag}.png")
            plt.close("all")
            R.plot_roc(y_test, np.array(m["_probs"]["test"]),
                       f"{rotulo} — {abordagem} (teste)", figdir / f"roc_{tag}.png")
            plt.close("all")

        # ensemble de 5 (resultado reprodutível reportado no relatório)
        ej = Q.ROOT / "exp" / ds / "ensemble5.json"
        if ej.exists():
            m = json.load(open(ej))["metrics_tta"]
            linhas.append({
                "Dataset": rotulo, "Modelo": "Fine-tuning (ensemble de 5 sementes)",
                "Configuração": "ensemble5",
                "Acurácia treino": m["train"]["accuracy"],
                "Acurácia validação": m["val"]["accuracy"],
                "Acurácia teste": m["test"]["accuracy"],
                "AUC-ROC (teste)": m["test"]["auc"],
                "Acurácia balanceada (teste)": m["test"]["balanced_accuracy"],
                "Classe majoritária (teste)": TRIVIAL[ds],
                "Tempo médio/época (s)": None, "Tempo total (s)": None,
                "Épocas": None, "Parâmetros": None,
            })
            R.plot_confusion(m["test"]["confusion_matrix"], R.CLASS_LABELS[ds],
                             f"{rotulo} — ensemble (teste)",
                             figdir / f"confusao_{ds}_ensemble.png")
            plt.close("all")

        if sementes:
            print(f"{rotulo}: sementes {st.mean(sementes):.3f} ± {st.stdev(sementes):.3f} "
                  f"(n={len(sementes)})")

    df = pd.DataFrame(linhas)
    out = Q.ROOT / "results" / "tabela_final.csv"
    df.to_csv(out, index=False)
    print("\n", df[["Dataset", "Modelo", "Acurácia treino", "Acurácia teste",
                    "AUC-ROC (teste)", "Tempo médio/época (s)"]].to_string(index=False))
    print("\n->", out)
    print("-> figuras em", figdir)

    # gráfico comparativo final
    fig, ax = plt.subplots(figsize=(9, 4.5))
    larg = 0.26
    rotulos = [R.DATASET_LABELS[d] for d in DATASETS]
    x = np.arange(len(rotulos))
    series = [
        ("CNN do zero", [df[(df.Dataset == r) & (df.Modelo.str.startswith("Baseline"))]
                         ["Acurácia teste"].iloc[0] for r in rotulos]),
        ("Fine-tuning", [df[(df.Dataset == r) & (df.Modelo == "Fine-tuning")]
                         ["Acurácia teste"].iloc[0] for r in rotulos]),
        ("Ensemble", [df[(df.Dataset == r) & (df.Modelo.str.contains("ensemble"))]
                      ["Acurácia teste"].iloc[0] for r in rotulos]),
    ]
    for i, (nome, vals) in enumerate(series):
        ax.bar(x + (i - 1) * larg, vals, larg, label=nome)
    for i, r in enumerate(rotulos):
        t = df[df.Dataset == r]["Classe majoritária (teste)"].iloc[0]
        ax.plot([i - 1.6 * larg, i + 1.6 * larg], [t, t], "--", color="crimson", lw=1.2,
                label="classe majoritária" if i == 0 else None)
    ax.set_xticks(x, rotulos)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("acurácia no teste")
    ax.set_title("Comparação final por dataset")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(Q.ROOT / "results" / "comparacao_final.png", dpi=140, bbox_inches="tight")
    print("-> results/comparacao_final.png")


if __name__ == "__main__":
    main()
