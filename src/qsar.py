"""
QSAR baseado em imagens moleculares 3D — biblioteca compartilhada.

Projeto 2 — Aprendizado Profundo (UNIVASF) — Prof. Rosalvo Neto.

Contém: carregamento dos datasets, arquiteturas (baseline CNN do zero e
fine-tuning de backbone ImageNet), callbacks de tempo, treino em estágios,
avaliação (acurácia train/val/test, AUC-ROC, matriz de confusão) e gráficos.

Semente global fixada em SEED = 42 para Python random, NumPy e TensorFlow.
"""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "data" / "3DQuimeraX"
RESULTS = ROOT / "results"

DATASETS = {
    "bace_c": DATA_ROOT / "dataset_bace_c",
    "bbbp": DATA_ROOT / "dataset_BBBP",
    "toxicidade": DATA_ROOT / "dataset_Toxicidade",
}

IMG_SIZE = (224, 224)
CHANNELS = 3


def set_seeds(seed: int = SEED) -> None:
    """Fixa a semente de Python, NumPy e TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)


def enable_gpu_memory_growth() -> None:
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass


# --------------------------------------------------------------------------
# Dados
# --------------------------------------------------------------------------

def load_split(dataset: str, split: str, img_size=IMG_SIZE):
    """Carrega um split inteiro em memória como (X uint8, y float32).

    Os conjuntos são pequenos (< 2k imagens), portanto mantê-los em RAM
    elimina I/O do laço de treino e torna o tempo por época estável.
    """
    path = DATASETS[dataset] / split
    ds = keras.utils.image_dataset_from_directory(
        path,
        labels="inferred",
        label_mode="binary",
        class_names=["class_0", "class_1"],
        color_mode="rgb",
        batch_size=None,
        image_size=img_size,
        shuffle=False,
        interpolation="bilinear",
    )
    xs, ys = [], []
    for x, y in ds.as_numpy_iterator():
        xs.append(x.astype(np.uint8))
        ys.append(y)
    X = np.stack(xs)
    y = np.array(ys, dtype=np.float32).reshape(-1, 1)
    return X, y


def tight_crop(X: np.ndarray, out_size=IMG_SIZE, margin=0.06, bg_thresh=245):
    """Recorta cada imagem na caixa que contém a molécula e redimensiona.

    As renderizações têm fundo branco e a molécula ocupa uma fração variável do
    quadro. Recortar a caixa delimitadora (mantendo proporção, com uma margem)
    aproveita toda a resolução da rede e remove a variação de escala que não
    carrega informação química.
    """
    from PIL import Image
    out = np.empty((len(X), out_size[0], out_size[1], 3), dtype=np.uint8)
    for i, img in enumerate(X):
        mask = (img < bg_thresh).any(axis=2)
        if not mask.any():
            box = (0, 0, img.shape[1], img.shape[0])
        else:
            ys, xs = np.where(mask)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            # quadrado centrado na caixa, para não distorcer a molécula
            cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
            half = max(y1 - y0, x1 - x0) / 2 * (1 + margin)
            box = (int(round(cx - half)), int(round(cy - half)),
                   int(round(cx + half)), int(round(cy + half)))
        im = Image.fromarray(img).crop(box)  # crop fora dos limites preenche com preto
        if box[0] < 0 or box[1] < 0 or box[2] > img.shape[1] or box[3] > img.shape[0]:
            canvas = Image.new("RGB", im.size, (255, 255, 255))
            canvas.paste(Image.fromarray(img),
                         (-box[0], -box[1]))
            im = canvas
        out[i] = np.asarray(im.resize((out_size[1], out_size[0]), Image.BICUBIC))
    return out


def load_dataset(dataset: str, img_size=IMG_SIZE, crop=False, margin=0.06, cache=True):
    """Carrega os três splits; com `crop=True` aplica o recorte justo.

    O resultado é guardado em cache (.npz) para que cada subprocesso de treino
    não precise decodificar milhares de PNGs de novo.
    """
    cdir = ROOT / "exp" / "_cache"
    cfile = cdir / f"{dataset}_{img_size[0]}_{int(bool(crop))}.npz"
    if cache and cfile.exists():
        z = np.load(cfile)
        return {s: (z[f"{s}_X"], z[f"{s}_y"]) for s in ("train", "val", "test")}
    data = {}
    for s in ("train", "val", "test"):
        X, y = load_split(dataset, s, IMG_SIZE if crop else img_size)
        if crop:
            X = tight_crop(X, out_size=img_size, margin=margin)
        data[s] = (X, y)
    if cache:
        cdir.mkdir(parents=True, exist_ok=True)
        np.savez(cfile, **{f"{k}_{n}": v for k, (Xv, yv) in data.items()
                           for n, v in (("X", Xv), ("y", yv))})
    return data


def class_weights(y: np.ndarray) -> dict:
    """Pesos inversamente proporcionais à frequência (balanceia classes)."""
    y = y.reshape(-1).astype(int)
    n = len(y)
    out = {}
    for c in (0, 1):
        cnt = max((y == c).sum(), 1)
        out[c] = n / (2.0 * cnt)
    return out


def make_tf_dataset(X, y, batch_size, shuffle, augment_layer=None, seed=SEED):
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        ds = ds.shuffle(len(X), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    if augment_layer is not None:
        ds = ds.map(lambda a, b: (augment_layer(a, training=True), b),
                    num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def build_augmentation(strength: str = "medium", seed: int = SEED):
    """Augmentação idêntica para baseline e fine-tuning (comparação justa).

    As imagens são renderizações 3D de moléculas sobre fundo branco; a
    orientação da câmera é arbitrária, então giros/espelhamentos preservam o
    rótulo. `fill_mode="constant"` com valor 255 mantém o fundo branco.
    """
    if strength == "none":
        return None
    cfg = {
        "light": dict(rot=0.08, zoom=0.10, trans=0.06, contrast=0.08),
        "medium": dict(rot=0.25, zoom=0.18, trans=0.10, contrast=0.12),
        "strong": dict(rot=0.50, zoom=0.25, trans=0.15, contrast=0.20),
    }[strength]
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical", seed=seed),
            layers.RandomRotation(cfg["rot"], fill_mode="constant", fill_value=255.0, seed=seed),
            layers.RandomZoom(cfg["zoom"], fill_mode="constant", fill_value=255.0, seed=seed),
            layers.RandomTranslation(cfg["trans"], cfg["trans"], fill_mode="constant",
                                     fill_value=255.0, seed=seed),
            layers.RandomContrast(cfg["contrast"], seed=seed),
        ],
        name="augmentation",
    )


# --------------------------------------------------------------------------
# Modelos
# --------------------------------------------------------------------------

BACKBONES = {
    "MobileNetV2": (keras.applications.MobileNetV2,
                    keras.applications.mobilenet_v2.preprocess_input),
    "EfficientNetB0": (keras.applications.EfficientNetB0,
                       keras.applications.efficientnet.preprocess_input),
    "EfficientNetV2B0": (keras.applications.EfficientNetV2B0,
                         keras.applications.efficientnet_v2.preprocess_input),
    "ResNet50V2": (keras.applications.ResNet50V2,
                   keras.applications.resnet_v2.preprocess_input),
    "DenseNet121": (keras.applications.DenseNet121,
                    keras.applications.densenet.preprocess_input),
    "ConvNeXtTiny": (keras.applications.ConvNeXtTiny, lambda x: x),
    "EfficientNetV2S": (keras.applications.EfficientNetV2S,
                        keras.applications.efficientnet_v2.preprocess_input),
    "ConvNeXtSmall": (keras.applications.ConvNeXtSmall, lambda x: x),
    "ResNet101V2": (keras.applications.ResNet101V2,
                    keras.applications.resnet_v2.preprocess_input),
}


def build_baseline(input_shape=IMG_SIZE + (CHANNELS,), filters=(32, 64, 128, 256),
                   dropout=0.4, dense=128, l2=1e-4, use_bn=True):
    """CNN do zero: blocos Conv-BN-ReLU-Conv-BN-ReLU-MaxPool + GAP + Dense.

    - Filtros dobram a cada bloco (32→256): compensa a redução espacial do pooling.
    - Kernel 3x3: padrão eficiente; dois 3x3 empilhados têm campo receptivo 5x5
      com menos parâmetros.
    - BatchNormalization estabiliza e acelera a convergência em dados pequenos.
    - GlobalAveragePooling no lugar de Flatten reduz drasticamente parâmetros
      (menos overfitting em ~1k imagens).
    - Dropout + L2 como regularização explícita.
    """
    reg = keras.regularizers.l2(l2) if l2 else None
    inp = keras.Input(shape=input_shape)
    x = layers.Rescaling(1.0 / 255.0)(inp)  # normalização: divisão por 255
    for i, f in enumerate(filters):
        for _ in range(2):
            x = layers.Conv2D(f, 3, padding="same", use_bias=not use_bn,
                              kernel_regularizer=reg)(x)
            if use_bn:
                x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D(2)(x)
        if i >= 1:
            x = layers.Dropout(dropout * 0.5)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    if dense:
        x = layers.Dense(dense, activation="relu", kernel_regularizer=reg)(x)
        x = layers.Dropout(dropout)(x)
    out = layers.Dense(1, activation="sigmoid", dtype="float32")(x)
    return keras.Model(inp, out, name="baseline_cnn")


def build_finetune(backbone="EfficientNetV2B0", input_shape=IMG_SIZE + (CHANNELS,),
                   dropout=0.3, dense=0, l2=0.0, pooling="avg"):
    """Backbone ImageNet + cabeça de classificação binária.

    O backbone começa congelado (estágio 1); `unfreeze_last` libera as últimas
    camadas no estágio 2.
    """
    ctor, preprocess = BACKBONES[backbone]
    reg = keras.regularizers.l2(l2) if l2 else None
    inp = keras.Input(shape=input_shape)
    x = layers.Lambda(preprocess, name="preprocess_input")(inp)
    base = ctor(include_top=False, weights="imagenet", input_shape=input_shape)
    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x) if pooling == "avg" else layers.GlobalMaxPooling2D()(x)
    x = layers.Dropout(dropout)(x)
    if dense:
        x = layers.Dense(dense, activation="relu", kernel_regularizer=reg)(x)
        x = layers.Dropout(dropout)(x)
    out = layers.Dense(1, activation="sigmoid", dtype="float32")(x)
    model = keras.Model(inp, out, name=f"finetune_{backbone}")
    model.base_model = base
    return model


def unfreeze_last(model, n_layers: int, keep_bn_frozen: bool = True):
    """Descongela as últimas `n_layers` camadas do backbone.

    BatchNorm permanece congelada por padrão: com batches pequenos, atualizar as
    estatísticas móveis de normalização desestabiliza o fine-tuning.
    """
    base = model.base_model
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    if keep_bn_frozen:
        for layer in base.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False
    return sum(1 for l in base.layers if l.trainable)


# --------------------------------------------------------------------------
# Callbacks / treino
# --------------------------------------------------------------------------

class TimeHistory(keras.callbacks.Callback):
    """Registra a duração (s) de cada época."""

    def __init__(self):
        super().__init__()
        self.times: list[float] = []

    def on_epoch_begin(self, epoch, logs=None):
        self._t0 = time.time()

    def on_epoch_end(self, epoch, logs=None):
        self.times.append(time.time() - self._t0)


def compile_model(model, lr, label_smoothing=0.0, clipnorm=None):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr, clipnorm=clipnorm),
        loss=keras.losses.BinaryCrossentropy(label_smoothing=label_smoothing),
        metrics=[keras.metrics.BinaryAccuracy(name="accuracy"),
                 keras.metrics.AUC(name="auc")],
    )
    return model


def standard_callbacks(ckpt_path, monitor="val_auc", patience=15, mode="max",
                       reduce_lr=True, rlr_patience=6, min_lr=1e-7):
    """EarlyStopping + ModelCheckpoint (obrigatórios) + ReduceLROnPlateau.

    Monitoramos `val_auc`: os datasets são desbalanceados (BBBP 75/25,
    Toxicidade 71/29), e a AUC é insensível ao limiar e ao desbalanceamento,
    sendo um sinal de seleção mais estável que `val_accuracy` em validações
    de ~100-200 imagens.
    """
    cbs = [
        keras.callbacks.ModelCheckpoint(str(ckpt_path), monitor=monitor, mode=mode,
                                        save_best_only=True, save_weights_only=True,
                                        verbose=0),
        keras.callbacks.EarlyStopping(monitor=monitor, mode=mode, patience=patience,
                                      restore_best_weights=False, verbose=0),
    ]
    if reduce_lr:
        cbs.append(keras.callbacks.ReduceLROnPlateau(
            monitor=monitor, mode=mode, factor=0.4, patience=rlr_patience,
            min_lr=min_lr, verbose=0))
    return cbs


# --------------------------------------------------------------------------
# Avaliação
# --------------------------------------------------------------------------

def predict_proba(model, X, batch_size=32, tta=0, seed=SEED):
    """Predição; com `tta>0` faz Test-Time Augmentation (média das probas).

    As vistas de TTA usam apenas transformações que preservam o rótulo
    (espelhamentos e pequenas rotações), coerentes com a augmentação de treino.
    """
    p = model.predict(X, batch_size=batch_size, verbose=0).reshape(-1)
    if tta <= 0:
        return p
    aug = keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical", seed=seed),
        layers.RandomRotation(0.15, fill_mode="constant", fill_value=255.0, seed=seed),
        layers.RandomZoom(0.10, fill_mode="constant", fill_value=255.0, seed=seed),
    ])
    acc = [p]
    for _ in range(tta):
        Xa = np.concatenate([
            aug(X[i:i + 128].astype("float32"), training=True).numpy()
            for i in range(0, len(X), 128)
        ])
        acc.append(model.predict(Xa, batch_size=batch_size, verbose=0).reshape(-1))
    return np.mean(acc, axis=0)


def binary_metrics(y_true, proba, threshold=0.5):
    from sklearn.metrics import roc_auc_score, confusion_matrix, f1_score
    y = np.asarray(y_true).reshape(-1).astype(int)
    pred = (proba >= threshold).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    try:
        auc = float(roc_auc_score(y, proba))
    except ValueError:
        auc = float("nan")
    return {
        "accuracy": float((pred == y).mean()),
        "balanced_accuracy": float(0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))),
        "auc": auc,
        "f1": float(f1_score(y, pred, zero_division=0)),
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "threshold": float(threshold),
    }


def best_threshold(y_true, proba, criterion="accuracy"):
    """Escolhe o limiar que maximiza o critério — ajustado SOMENTE na validação."""
    y = np.asarray(y_true).reshape(-1).astype(int)
    grid = np.unique(np.round(np.concatenate([[0.5], proba]), 4))
    best, best_s = 0.5, -1.0
    for t in grid:
        pred = (proba >= t).astype(int)
        if criterion == "accuracy":
            s = (pred == y).mean()
        else:
            tp = ((pred == 1) & (y == 1)).sum(); fn = ((pred == 0) & (y == 1)).sum()
            tn = ((pred == 0) & (y == 0)).sum(); fp = ((pred == 1) & (y == 0)).sum()
            s = 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))
        if s > best_s:
            best, best_s = float(t), float(s)
    return best


def evaluate_all(model, data, tta=0, threshold=None, tune_threshold_on_val=True):
    """Avalia em train/val/test. O limiar é calibrado na validação (nunca no teste)."""
    probs = {s: predict_proba(model, data[s][0], tta=tta) for s in ("train", "val", "test")}
    if threshold is None:
        threshold = (best_threshold(data["val"][1], probs["val"])
                     if tune_threshold_on_val else 0.5)
    out = {s: binary_metrics(data[s][1], probs[s], threshold) for s in probs}
    out["threshold"] = threshold
    out["_probs"] = {s: probs[s].tolist() for s in probs}
    return out


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)
