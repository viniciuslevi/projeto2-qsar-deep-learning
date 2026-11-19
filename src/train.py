"""Runner de experimentos: treina um modelo e salva métricas/histórico em JSON.

Uso:
  python src/train.py --dataset bbbp --approach finetune --backbone EfficientNetV2B0
  python src/train.py --dataset bace_c --approach baseline
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import qsar as Q


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=list(Q.DATASETS))
    p.add_argument("--approach", required=True, choices=["baseline", "finetune"])
    p.add_argument("--backbone", default="EfficientNetV2B0", choices=list(Q.BACKBONES))
    p.add_argument("--tag", default="")
    p.add_argument("--seed", type=int, default=Q.SEED)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--crop", type=int, default=0)
    p.add_argument("--augment", default="medium", choices=["none", "light", "medium", "strong"])
    p.add_argument("--class-weight", type=int, default=1)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--monitor", default="val_auc")
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--dense", type=int, default=None)
    p.add_argument("--l2", type=float, default=None)
    # baseline
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--patience", type=int, default=25)
    # finetune
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--head-epochs", type=int, default=25)
    p.add_argument("--head-patience", type=int, default=8)
    p.add_argument("--ft-lr", type=float, default=1e-4)
    p.add_argument("--ft-epochs", type=int, default=80)
    p.add_argument("--ft-patience", type=int, default=15)
    p.add_argument("--unfreeze", type=int, default=60)
    p.add_argument("--unfreeze-bn", type=int, default=0)
    p.add_argument("--tta", type=int, default=8)
    p.add_argument("--outdir", default=None)
    return p.parse_args(argv)


def run(args, data=None, verbose=1):
    import gc
    from tensorflow import keras as _k
    _k.backend.clear_session()   # libera a GPU entre execuções do laço
    gc.collect()
    Q.enable_gpu_memory_growth()
    Q.set_seeds(args.seed)

    name = args.tag or f"{args.dataset}_{args.approach}"
    outdir = Path(args.outdir) if args.outdir else Q.ROOT / "exp" / args.dataset
    outdir.mkdir(parents=True, exist_ok=True)
    ckpt = outdir / f"{name}.weights.h5"

    if data is None:
        data = Q.load_dataset(args.dataset, img_size=(args.img_size, args.img_size),
                              crop=bool(args.crop))
    Xtr, ytr = data["train"]
    val = data["val"]

    aug = Q.build_augmentation(args.augment, seed=args.seed)
    train_ds = Q.make_tf_dataset(Xtr, ytr, args.batch, shuffle=True,
                                 augment_layer=aug, seed=args.seed)
    val_ds = Q.make_tf_dataset(val[0], val[1], args.batch, shuffle=False)
    cw = Q.class_weights(ytr) if args.class_weight else None

    hist_all: dict[str, list] = {}
    epoch_times: list[float] = []
    t_start = time.time()

    def merge(h):
        for k, v in h.history.items():
            hist_all.setdefault(k, []).extend([float(x) for x in v])

    if args.approach == "baseline":
        model = Q.build_baseline(
            input_shape=(args.img_size, args.img_size, 3),
            dropout=0.4 if args.dropout is None else args.dropout,
            dense=128 if args.dense is None else args.dense,
            l2=1e-4 if args.l2 is None else args.l2,
        )
        Q.compile_model(model, args.lr, args.label_smoothing)
        th = Q.TimeHistory()
        cbs = Q.standard_callbacks(ckpt, monitor=args.monitor, patience=args.patience) + [th]
        h = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs,
                      class_weight=cw, callbacks=cbs, verbose=verbose)
        merge(h)
        epoch_times += th.times
        stage_info = {"stages": 1, "epochs": len(th.times)}
    else:
        model = Q.build_finetune(
            args.backbone,
            input_shape=(args.img_size, args.img_size, 3),
            dropout=0.3 if args.dropout is None else args.dropout,
            dense=0 if args.dense is None else args.dense,
            l2=0.0 if args.l2 is None else args.l2,
        )
        # Estágio 1 — só a cabeça (backbone congelado)
        Q.compile_model(model, args.head_lr, args.label_smoothing)
        th1 = Q.TimeHistory()
        cbs = Q.standard_callbacks(ckpt, monitor=args.monitor,
                                   patience=args.head_patience, reduce_lr=False) + [th1]
        h1 = model.fit(train_ds, validation_data=val_ds, epochs=args.head_epochs,
                       class_weight=cw, callbacks=cbs, verbose=verbose)
        merge(h1)
        epoch_times += th1.times
        n_head = len(th1.times)

        # Estágio 2 — descongela as últimas camadas, LR baixo
        model.load_weights(ckpt)
        n_train = Q.unfreeze_last(model, args.unfreeze, keep_bn_frozen=not args.unfreeze_bn)
        Q.compile_model(model, args.ft_lr, args.label_smoothing, clipnorm=1.0)
        th2 = Q.TimeHistory()
        cbs = Q.standard_callbacks(ckpt, monitor=args.monitor,
                                   patience=args.ft_patience) + [th2]
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=args.ft_epochs,
                       class_weight=cw, callbacks=cbs, verbose=verbose)
        merge(h2)
        epoch_times += th2.times
        stage_info = {"stages": 2, "epochs_head": n_head, "epochs_ft": len(th2.times),
                      "trainable_backbone_layers": int(n_train)}

    total_time = time.time() - t_start
    # Carrega o MELHOR checkpoint antes de avaliar no teste (requisito 5.6)
    model.load_weights(ckpt)

    res_tta = Q.evaluate_all(model, data, tta=args.tta)
    res_plain = Q.evaluate_all(model, data, tta=0)

    out = {
        "name": name,
        "config": vars(args),
        "stage_info": stage_info,
        "epoch_times": epoch_times,
        "mean_epoch_time_s": float(np.mean(epoch_times)) if epoch_times else None,
        "total_train_time_s": float(total_time),
        "n_params": int(model.count_params()),
        "history": hist_all,
        "metrics": res_plain,
        "metrics_tta": res_tta,
        "checkpoint": str(ckpt),
    }
    Q.save_json(out, outdir / f"{name}.json")
    if verbose:
        for tagname, r in (("plain", res_plain), ("tta", res_tta)):
            print(f"[{name}:{tagname}] train={r['train']['accuracy']:.4f} "
                  f"val={r['val']['accuracy']:.4f} test={r['test']['accuracy']:.4f} "
                  f"auc={r['test']['auc']:.4f} bal={r['test']['balanced_accuracy']:.4f}")
    return out


if __name__ == "__main__":
    run(parse_args())
