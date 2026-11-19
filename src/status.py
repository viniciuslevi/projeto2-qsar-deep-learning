"""Gera o CSV de status consumido pelo painel do projeto."""

import csv
import json
from pathlib import Path

import qsar as Q

LABELS = {"bace_c": "BACE_C", "bbbp": "BBBP", "toxicidade": "Toxicidade"}
# acurácia da classe majoritária no teste (linha de base trivial)
TRIVIAL = {"bace_c": 78 / 133, "bbbp": 161 / 200, "toxicidade": 69 / 103}

FIELDS = ["dataset", "run", "abordagem", "val_acc", "val_auc", "test_acc",
          "test_auc", "test_bal_acc", "linha_base_trivial", "seg_por_epoca", "seg_total"]


def kind(name):
    if name.startswith("base"):
        return "CNN do zero"
    return "Fine-tuning"


def main(out=None):
    out = Path(out or Q.ROOT / "results" / "status.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in ["bbbp", "bace_c", "toxicidade"]:
        p = Q.ROOT / "exp" / ds / "sweep.jsonl"
        if not p.exists():
            continue
        for line in open(p):
            r = json.loads(line)
            rows.append({
                "dataset": LABELS[ds], "run": r["name"], "abordagem": kind(r["name"]),
                "val_acc": round(r["val_acc"], 4), "val_auc": round(r["val_auc"], 4),
                "test_acc": round(r["test_acc"], 4), "test_auc": round(r["test_auc"], 4),
                "test_bal_acc": round(r["test_bal_acc"], 4),
                "linha_base_trivial": round(TRIVIAL[ds], 4),
                "seg_por_epoca": round(r["mean_epoch_s"], 2),
                "seg_total": round(r["total_s"], 1),
            })
        # ensembles não passam pelo sweep.jsonl: lidos dos JSON próprios
        for ej in sorted((Q.ROOT / "exp" / ds).glob("ensemble*.json")):
            e = json.load(open(ej))
            m = e["metrics_tta"]
            rows.append({
                "dataset": LABELS[ds], "run": ej.stem, "abordagem": "Ensemble",
                "val_acc": round(m["val"]["accuracy"], 4), "val_auc": round(m["val"]["auc"], 4),
                "test_acc": round(m["test"]["accuracy"], 4),
                "test_auc": round(m["test"]["auc"], 4),
                "test_bal_acc": round(m["test"]["balanced_accuracy"], 4),
                "linha_base_trivial": round(TRIVIAL[ds], 4),
                "seg_por_epoca": 0, "seg_total": 0,
            })

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} execuções -> {out}")
    return out


if __name__ == "__main__":
    main()
