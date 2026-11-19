"""Driver de busca de configuração.

A seleção de configuração usa SEMPRE o conjunto de validação; o teste é
reportado apenas ao final, nunca usado para escolher nada.

Uso:
  python src/sweep.py screen --dataset bbbp
  python src/sweep.py refine --dataset bbbp --backbone EfficientNetV2B0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import qsar as Q
import train as T


def _score(res):
    """Critério de seleção: AUC de validação + acurácia de validação."""
    v = res["metrics_tta"]["val"]
    return v["auc"] + v["accuracy"]


def ja_feito(dataset, name):
    """True se essa execução já terminou (permite retomar após interrupção)."""
    out = Q.ROOT / "exp" / dataset
    if not (out / f"{name}.json").exists():
        return False
    p = out / "sweep.jsonl"
    if not p.exists():
        return False
    return any(json.loads(l)["name"] == name for l in open(p))


def pular(dataset, name):
    print(f"  (pulando {name}: já concluído)", flush=True)
    rows = [json.loads(l) for l in open(Q.ROOT / "exp" / dataset / "sweep.jsonl")]
    return [r for r in rows if r["name"] == name][-1]


def rodar_com_retry(argv, data=None, batch_inicial=32, verbose=0):
    """Executa um treino em SUBPROCESSO próprio e devolve o JSON de resultado.

    Isolar cada treino é essencial num laço longo: um estouro de memória da GPU
    deixa o contexto CUDA em estado inconsistente, e dentro do mesmo processo
    todas as execuções seguintes falham em cascata. Um subprocesso por treino
    também garante que a memória seja devolvida ao sistema ao final de cada um.
    Se faltar memória, tenta de novo com batch menor.
    """
    import subprocess

    tag = argv[argv.index("--tag") + 1]
    outdir = Path(argv[argv.index("--outdir") + 1])
    jpath = outdir / f"{tag}.json"
    py = str(Q.ROOT / ".venv" / "bin" / "python")
    env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL="3")

    erro = None
    for batch in [b for b in (batch_inicial, 16, 8, 4) if b <= batch_inicial]:
        argv_b = list(argv)
        if "--batch" in argv_b:
            argv_b[argv_b.index("--batch") + 1] = str(batch)
        else:
            argv_b += ["--batch", str(batch)]
        if jpath.exists():
            jpath.unlink()
        proc = subprocess.run([py, "-u", str(Q.ROOT / "src" / "train.py")] + argv_b,
                              cwd=str(Q.ROOT / "src"), env=env,
                              capture_output=True, text=True)
        if proc.returncode == 0 and jpath.exists():
            with open(jpath) as f:
                return json.load(f)
        cauda = (proc.stderr or "")[-1500:]
        erro = RuntimeError(f"train.py saiu com {proc.returncode}: {cauda.strip()[-400:]}")
        # qualquer falha é tratada como possível falta de memória: tentar batch menor
        # é barato, e distinguir as mensagens de erro da GPU não é confiável.
        print(f"  !! falhou em batch={batch} ({cauda.strip()[-160:]}); tentando menor",
              flush=True)
    raise erro


def log_row(dataset, name, res, path):
    v, t = res["metrics_tta"]["val"], res["metrics_tta"]["test"]
    row = {
        "dataset": dataset, "name": name,
        "val_acc": v["accuracy"], "val_auc": v["auc"],
        "test_acc": t["accuracy"], "test_auc": t["auc"],
        "test_bal_acc": t["balanced_accuracy"],
        "mean_epoch_s": res["mean_epoch_time_s"],
        "total_s": res["total_train_time_s"],
        "score": _score(res),
    }
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"  -> {name}: val_acc={v['accuracy']:.3f} val_auc={v['auc']:.3f} "
          f"| test_acc={t['accuracy']:.3f} test_auc={t['auc']:.3f}", flush=True)
    return row


def screen(dataset, backbones=None, data=None):
    """Triagem rápida de backbones (orçamento curto)."""
    backbones = backbones or ["EfficientNetV2B0", "ResNet50V2", "DenseNet121",
                              "MobileNetV2", "ConvNeXtTiny"]
    out = Q.ROOT / "exp" / dataset
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for bb in backbones:
        name = f"screen_{bb}"
        if ja_feito(dataset, name):
            rows.append(pular(dataset, name)); continue
        print(f"[screen] {dataset} / {bb}", flush=True)
        argv = [
            "--dataset", dataset, "--approach", "finetune", "--backbone", bb,
            "--tag", name, "--head-epochs", "15", "--head-patience", "6",
            "--ft-epochs", "35", "--ft-patience", "10", "--tta", "4",
            "--outdir", str(out),
        ]
        try:
            res = rodar_com_retry(argv, data)
        except Exception as e:
            print(f"  !! {name} falhou: {type(e).__name__}", flush=True)
            continue
        rows.append(log_row(dataset, name, res, out / "sweep.jsonl"))
    rows.sort(key=lambda r: -r["score"])
    print("\n[screen] ranking:", [(r["name"], round(r["score"], 3)) for r in rows])
    return rows


def refine(dataset, backbone, data=None, seeds=(42,)):
    """Busca de hiperparâmetros com orçamento completo no backbone escolhido."""
    out = Q.ROOT / "exp" / dataset
    grid = [
        dict(augment="medium", unfreeze=60, ft_lr=1e-4, dropout=0.3),
        dict(augment="strong", unfreeze=60, ft_lr=1e-4, dropout=0.4),
        dict(augment="medium", unfreeze=200, ft_lr=5e-5, dropout=0.3),
        dict(augment="medium", unfreeze=1000, ft_lr=3e-5, dropout=0.3),
        dict(augment="light", unfreeze=60, ft_lr=1e-4, dropout=0.2),
    ]
    rows = []
    for i, g in enumerate(grid):
        for seed in seeds:
            name = f"ref{i}_{backbone}_s{seed}"
            if ja_feito(dataset, name):
                rows.append(pular(dataset, name)); continue
            print(f"[refine] {dataset} / {name} / {g}", flush=True)
            argv = ["--dataset", dataset, "--approach", "finetune",
                    "--backbone", backbone, "--tag", name, "--seed", str(seed),
                    "--augment", g["augment"], "--unfreeze", str(g["unfreeze"]),
                    "--ft-lr", str(g["ft_lr"]), "--dropout", str(g["dropout"]),
                    "--outdir", str(out)]
            try:
                res = rodar_com_retry(argv, data)
            except Exception as e:
                print(f"  !! {name} falhou: {type(e).__name__}", flush=True)
                continue
            rows.append(log_row(dataset, name, res, out / "sweep.jsonl"))
    rows.sort(key=lambda r: -r["score"])
    print("\n[refine] ranking:", [(r["name"], round(r["score"], 3)) for r in rows])
    return rows


def baseline_sweep(dataset, data=None):
    """Busca de configuração para a CNN do zero."""
    out = Q.ROOT / "exp" / dataset
    grid = [
        dict(augment="medium", dropout=0.4, lr=1e-3, l2=1e-4),
        dict(augment="strong", dropout=0.5, lr=1e-3, l2=1e-4),
        dict(augment="medium", dropout=0.3, lr=3e-4, l2=1e-5),
        dict(augment="light", dropout=0.4, lr=1e-3, l2=1e-4),
    ]
    rows = []
    for i, g in enumerate(grid):
        name = f"base{i}"
        if ja_feito(dataset, name):
            rows.append(pular(dataset, name)); continue
        print(f"[baseline] {dataset} / {name} / {g}", flush=True)
        argv = ["--dataset", dataset, "--approach", "baseline", "--tag", name,
                "--augment", g["augment"], "--dropout", str(g["dropout"]),
                "--lr", str(g["lr"]), "--l2", str(g["l2"]),
                "--outdir", str(out)]
        try:
            res = rodar_com_retry(argv, data)
        except Exception as e:
            print(f"  !! {name} falhou: {type(e).__name__}", flush=True)
            continue
        rows.append(log_row(dataset, name, res, out / "sweep.jsonl"))
    rows.sort(key=lambda r: -r["score"])
    print("\n[baseline] ranking:", [(r["name"], round(r["score"], 3)) for r in rows])
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["screen", "refine", "baseline"])
    p.add_argument("--dataset", required=True)
    p.add_argument("--backbone", default="EfficientNetV2B0")
    p.add_argument("--seeds", default="42")
    a = p.parse_args()
    Q.enable_gpu_memory_growth()
    data = Q.load_dataset(a.dataset)
    t0 = time.time()
    if a.stage == "screen":
        screen(a.dataset, data=data)
    elif a.stage == "refine":
        refine(a.dataset, a.backbone, data=data,
               seeds=tuple(int(s) for s in a.seeds.split(",")))
    else:
        baseline_sweep(a.dataset, data=data)
    print(f"[done] {a.stage} {a.dataset} em {time.time()-t0:.0f}s")
