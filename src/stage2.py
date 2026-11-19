"""Etapa 2 da busca: variantes de entrada, backbones maiores, sementes e ensemble.

Roda depois da varredura inicial. Toda escolha continua sendo feita pela
validação; o teste só é reportado.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import qsar as Q
import train as T
import sweep as S


def best_screen_backbone(dataset):
    rows = [json.loads(l) for l in open(Q.ROOT / "exp" / dataset / "sweep.jsonl")]
    cand = [r for r in rows if r["name"].startswith("screen_")]
    if not cand:
        return "EfficientNetV2B0"
    return max(cand, key=lambda r: r["score"])["name"].replace("screen_", "")


def variants(dataset, backbone):
    """Testa recorte justo e resolução maior (fine-tuning)."""
    out = Q.ROOT / "exp" / dataset
    combos = [
        ("v_crop224", dict(img=224, crop=1)),
        ("v_plain288", dict(img=288, crop=0)),
        ("v_crop288", dict(img=288, crop=1)),
    ]
    rows = []
    for tag, c in combos:
        name = f"{tag}_{backbone}"
        if S.ja_feito(dataset, name):
            rows.append(S.pular(dataset, name)); continue
        print(f"[variants] {dataset} / {name} / {c}", flush=True)
        argv = ["--dataset", dataset, "--approach", "finetune", "--backbone", backbone,
                "--tag", name, "--img-size", str(c["img"]), "--crop", str(c["crop"]),
                "--batch", "16" if c["img"] > 256 else "32",
                "--head-epochs", "20", "--head-patience", "7",
                "--ft-epochs", "60", "--ft-patience", "14",
                "--outdir", str(out)]
        try:
            res = S.rodar_com_retry(argv, None, batch_inicial=16 if c["img"] > 256 else 32)
        except Exception as e:
            print(f"  !! {name} falhou: {type(e).__name__}", flush=True)
            continue
        rows.append(S.log_row(dataset, name, res, out / "sweep.jsonl"))
    return rows


def big_backbones(dataset, img=224, crop=0,
                  backbones=("EfficientNetV2S", "ConvNeXtSmall", "ResNet101V2")):
    out = Q.ROOT / "exp" / dataset
    rows = []
    for bb in backbones:
        if bb not in Q.BACKBONES:
            continue
        name = f"big_{bb}_i{img}c{crop}"
        if S.ja_feito(dataset, name):
            rows.append(S.pular(dataset, name)); continue
        print(f"[big] {dataset} / {name}", flush=True)
        argv = ["--dataset", dataset, "--approach", "finetune", "--backbone", bb,
                "--tag", name, "--img-size", str(img), "--crop", str(crop),
                "--batch", "16", "--head-epochs", "20", "--head-patience", "7",
                "--ft-epochs", "60", "--ft-patience", "14", "--outdir", str(out)]
        try:
            res = S.rodar_com_retry(argv, None, batch_inicial=16)
            rows.append(S.log_row(dataset, name, res, out / "sweep.jsonl"))
        except Exception as e:
            print(f"  !! {bb} falhou: {e}", flush=True)
    return rows


def seeds(dataset, cfg_name, seeds=(1, 7, 13, 21, 42)):
    """Retreina a melhor configuração com várias sementes (para ensemble)."""
    out = Q.ROOT / "exp" / dataset
    cfg = json.load(open(out / f"{cfg_name}.json"))["config"]
    img, crop = cfg.get("img_size", 224), cfg.get("crop", 0)
    rows = []
    for sd in seeds:
        name = f"seed{sd}_{cfg_name}"
        if S.ja_feito(dataset, name):
            rows.append(S.pular(dataset, name)); continue
        print(f"[seeds] {dataset} / {name}", flush=True)
        argv = ["--dataset", dataset, "--approach", cfg["approach"],
                "--backbone", cfg["backbone"], "--tag", name, "--seed", str(sd),
                "--img-size", str(img), "--crop", str(crop),
                "--batch", str(cfg["batch"]), "--augment", cfg["augment"],
                "--dropout", str(cfg["dropout"]) if cfg.get("dropout") is not None else "0.3",
                "--unfreeze", str(cfg["unfreeze"]), "--ft-lr", str(cfg["ft_lr"]),
                "--outdir", str(out)]
        try:
            res = S.rodar_com_retry(argv, None, batch_inicial=int(cfg["batch"]))
        except Exception as e:
            print(f"  !! {name} falhou: {type(e).__name__}", flush=True)
            continue
        rows.append(S.log_row(dataset, name, res, out / "sweep.jsonl"))
    return rows


def ensemble(dataset, names, data=None, tag="ensemble"):
    """Média das probabilidades de vários modelos; limiar calibrado na validação."""
    out = Q.ROOT / "exp" / dataset
    probs = {}
    for split in ("train", "val", "test"):
        acc = []
        for n in names:
            r = json.load(open(out / f"{n}.json"))
            acc.append(np.array(r["metrics_tta"]["_probs"][split]))
        probs[split] = np.mean(acc, axis=0)
    data = data or Q.load_dataset(dataset)
    th = Q.best_threshold(data["val"][1], probs["val"])
    res = {s: Q.binary_metrics(data[s][1], probs[s], th) for s in probs}
    res["threshold"] = th
    res["members"] = list(names)
    Q.save_json({"name": tag, "metrics_tta": res, "metrics": res,
                 "mean_epoch_time_s": None, "total_train_time_s": None,
                 "n_params": None, "history": {}, "config": {"members": list(names)}},
                out / f"{tag}.json")
    print(f"[ensemble:{dataset}] {len(names)} modelos -> val={res['val']['accuracy']:.4f} "
          f"test={res['test']['accuracy']:.4f} auc={res['test']['auc']:.4f} "
          f"bal={res['test']['balanced_accuracy']:.4f}", flush=True)
    return res
