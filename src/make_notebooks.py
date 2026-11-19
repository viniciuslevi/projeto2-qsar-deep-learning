"""Gera os três notebooks de entrega (um por dataset) a partir das melhores configurações.

Cada notebook é autoexplicativo: carrega os dados, define as duas arquiteturas,
treina as duas, avalia (acurácia treino/val/teste, AUC-ROC, matriz de confusão),
plota curvas de aprendizado e mede tempos.

Uso: python src/make_notebooks.py
"""

from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf

import qsar as Q

TITULOS = {
    "bace_c": ("BACE_C", "inibição da enzima BACE-1 (alvo ligado à Doença de Alzheimer)",
               "não inibidor", "inibidor"),
    "bbbp": ("BBBP", "penetração da barreira hematoencefálica",
             "não penetra a BHE", "penetra a BHE"),
    "toxicidade": ("Toxicidade", "sinalização de toxicidade em triagem de segurança",
                   "não tóxico", "tóxico"),
}


def md(txt):
    return nbf.v4.new_markdown_cell(txt.strip())


def code(txt):
    return nbf.v4.new_code_cell(txt.strip())


def build(dataset, cfg_base, cfg_ft):
    nome, contexto, c0, c1 = TITULOS[dataset]
    cells = []

    cells.append(md(f"""
# QSAR por imagens moleculares 3D — {nome}

**Projeto 2 — Aprendizado Profundo (UNIVASF)** · Prof. Rosalvo Neto

Tarefa: classificação binária de **{contexto}** a partir de renderizações 3D da molécula.
`class_0` = {c0}; `class_1` = {c1}.

Duas abordagens são treinadas e comparadas sob o mesmo protocolo:

1. **Baseline** — CNN construída do zero, com quatro blocos convolucionais.
2. **Fine-tuning** — backbone `{cfg_ft['backbone']}` pré-treinado na ImageNet, com
   descongelamento parcial em dois estágios.

**Semente aleatória fixa: 42** para `random`, `numpy` e `tensorflow`. A configuração
abaixo foi escolhida por busca sistemática avaliada **apenas no conjunto de validação**;
o conjunto de teste não participou de nenhuma decisão.

**Comparação justa:** as duas abordagens usam exatamente o mesmo tamanho de entrada
({cfg_ft['img_size']}×{cfg_ft['img_size']}×3), o mesmo protocolo de augmentação, o mesmo
`batch_size` e os mesmos callbacks. A única diferença de normalização é a exigida por cada
modelo: a baseline divide por 255 (camada `Rescaling`) e o fine-tuning usa o
`preprocess_input` do backbone, como a documentação do Keras exige.
"""))

    cells.append(code(f"""
import os, sys, time, json
sys.path.append(os.path.abspath("../src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras

import qsar as Q
import report as R

%matplotlib inline

Q.enable_gpu_memory_growth()
Q.set_seeds(42)          # semente fixa: Python random, NumPy e TensorFlow

DATASET = "{dataset}"
IMG = {cfg_ft['img_size']}
CROP = {bool(cfg_ft.get('crop', 0))}
print("TensorFlow", tf.__version__, "| GPU:", tf.config.list_physical_devices("GPU"))
"""))

    cells.append(md("""
## 1. Dados

As imagens já vêm organizadas em `train/val/test` com as pastas `class_0` e `class_1`.
Os conjuntos são pequenos (cerca de mil imagens de treino), então carregamos tudo em
memória: isso elimina I/O do laço de treino e deixa o tempo por época estável, o que
importa para a comparação de tempos pedida no item 6.3.
"""))

    cells.append(code("""
data = Q.load_dataset(DATASET, img_size=(IMG, IMG), crop=CROP)
for split, (X, y) in data.items():
    n1 = int(y.sum()); n = len(y)
    print(f"{split:5s}: {n:5d} imagens | class_0={n-n1:4d} class_1={n1:4d} "
          f"| shape={X.shape[1:]}")

maioria = 1 - data["test"][1].mean() if data["test"][1].mean() < 0.5 else data["test"][1].mean()
print(f"\\nAcerto da classe majoritária no teste: {float(maioria):.1%} "
      "(piso que o modelo precisa superar)")
"""))

    cells.append(code("""
# Amostras das duas classes
fig, axes = plt.subplots(2, 6, figsize=(14, 5))
X, y = data["train"]
for linha, classe in enumerate([0, 1]):
    idx = np.where(y.reshape(-1) == classe)[0][:6]
    for col, i in enumerate(idx):
        axes[linha, col].imshow(X[i]); axes[linha, col].axis("off")
    axes[linha, 0].set_title(f"class_{classe}", loc="left")
fig.suptitle("Amostras de treino"); fig.tight_layout(); plt.show()
"""))

    cells.append(md(f"""
## 2. Augmentação e desbalanceamento

A câmera que gerou cada renderização tem orientação arbitrária, então espelhamentos e
rotações **preservam o rótulo**: são augmentações seguras neste domínio. O preenchimento
usa branco (`fill_value=255`), igual ao fundo das imagens, para não criar bordas pretas
artificiais que a rede aprenderia a usar como atalho.

A mesma augmentação é aplicada às duas abordagens — exigência de comparação justa do
item 5.4 da especificação.

As classes são desbalanceadas, então usamos `class_weight` inversamente proporcional à
frequência: sem isso, a rede tende a prever sempre a classe majoritária.
"""))

    cells.append(code(f"""
AUG = "{cfg_ft['augment']}"
BATCH = {cfg_ft['batch']}

aug = Q.build_augmentation(AUG, seed=42)
cw = Q.class_weights(data["train"][1])
print("pesos de classe:", {{k: round(v, 3) for k, v in cw.items()}})

train_ds = Q.make_tf_dataset(*data["train"], BATCH, shuffle=True, augment_layer=aug, seed=42)
val_ds   = Q.make_tf_dataset(*data["val"],   BATCH, shuffle=False)

# Efeito visual da augmentação
lote = next(iter(train_ds))[0].numpy().astype("uint8")
fig, axes = plt.subplots(1, 6, figsize=(14, 2.6))
for i, ax in enumerate(axes):
    ax.imshow(lote[i]); ax.axis("off")
fig.suptitle("Imagens após augmentação"); fig.tight_layout(); plt.show()
"""))

    cells.append(md("""
## 3. Abordagem 1 — CNN do zero (baseline)

Escolhas e justificativas:

- **Quatro blocos** `Conv-BN-ReLU ×2 → MaxPool` (a especificação pede no mínimo três).
  Dois `Conv 3×3` empilhados cobrem um campo receptivo 5×5 com menos parâmetros e uma
  não-linearidade a mais do que um único `Conv 5×5`.
- **Filtros 32 → 64 → 128 → 256**: dobram a cada bloco para compensar a redução espacial
  do pooling, mantendo a capacidade por estágio aproximadamente constante.
- **BatchNormalization** em cada convolução: estabiliza a escala das ativações e permite
  taxa de aprendizado maior, o que importa com poucos dados e treino do zero.
- **GlobalAveragePooling** em vez de `Flatten`: reduz drasticamente o número de parâmetros
  da cabeça densa, e é a principal defesa contra overfitting num conjunto de ~1k imagens.
- **Dropout + regularização L2**: regularização explícita adicional.
- **Sigmoid + binary cross-entropy**: saída natural para classificação binária, e dá a
  probabilidade de que a AUC-ROC precisa.
"""))

    cells.append(code(f"""
Q.set_seeds(42)
baseline = Q.build_baseline(
    input_shape=(IMG, IMG, 3),
    dropout={cfg_base.get('dropout') or 0.4},
    dense=128,
    l2={cfg_base.get('l2') or 1e-4},
)
Q.compile_model(baseline, lr={cfg_base.get('lr', 1e-3)}, label_smoothing={cfg_base.get('label_smoothing', 0.05)})
baseline.summary()
"""))

    cells.append(md("""
### Callbacks (item 5.5)

`ModelCheckpoint` e `EarlyStopping` monitoram **`val_auc`**. A escolha é deliberada: os
conjuntos são desbalanceados e a validação tem poucas centenas de imagens, então
`val_accuracy` varia em degraus grosseiros e depende do limiar de 0,5. A AUC é insensível
ao limiar e ao desbalanceamento, servindo como sinal de seleção mais estável.
`ReduceLROnPlateau` reduz a taxa de aprendizado quando a métrica estaciona.

O melhor checkpoint é **recarregado antes da avaliação no teste** (item 5.6).
"""))

    cells.append(code(f"""
ckpt_base = "../exp/{dataset}/notebook_baseline.weights.h5"
tempo_base = Q.TimeHistory()        # cronometra cada época (item 6.3)
cbs = Q.standard_callbacks(ckpt_base, monitor="val_auc", patience={cfg_base.get('patience', 25)}) + [tempo_base]

t0 = time.time()
hist_base = baseline.fit(train_ds, validation_data=val_ds,
                         epochs={cfg_base.get('epochs', 150)}, class_weight=cw,
                         callbacks=cbs, verbose=2)
tempo_total_base = time.time() - t0
baseline.load_weights(ckpt_base)    # melhor checkpoint antes do teste
print(f"\\nÉpocas: {{len(tempo_base.times)}} | média {{np.mean(tempo_base.times):.1f}} s/época "
      f"| total {{tempo_total_base:.0f}} s")
"""))

    cells.append(md(f"""
## 4. Abordagem 2 — Fine-tuning de backbone ImageNet

**Backbone escolhido: `{cfg_ft['backbone']}`.** A escolha foi feita por triagem empírica:
cinco backbones (MobileNetV2, EfficientNetV2B0, ResNet50V2, DenseNet121, ConvNeXtTiny)
foram treinados com orçamento curto e comparados **pela validação**; o vencedor seguiu para
o refino de hiperparâmetros. Isso evita escolher o backbone por reputação quando o domínio
(renderizações 3D sintéticas sobre fundo branco) é muito distinto da ImageNet.

**Estratégia de descongelamento, em dois estágios:**

1. **Estágio 1 — backbone congelado.** Só a cabeça de classificação treina, com
   `lr={cfg_ft['head_lr']}`. Com a cabeça inicializada aleatoriamente, os gradientes dos
   primeiros passos são grandes e destruiriam os pesos pré-treinados se o backbone já
   estivesse solto.
2. **Estágio 2 — últimas {cfg_ft['unfreeze']} camadas liberadas**, com `lr={cfg_ft['ft_lr']}`
   (uma ordem de grandeza menor). As camadas iniciais detectam bordas e texturas genéricas,
   que seguem úteis; as finais codificam conceitos de objetos da ImageNet e são as que
   precisam ser readaptadas ao domínio molecular.

As camadas `BatchNormalization` permanecem congeladas no estágio 2: com batches pequenos,
atualizar as estatísticas móveis desestabiliza o fine-tuning — é a recomendação do próprio
guia de transfer learning do Keras.
"""))

    cells.append(code(f"""
Q.set_seeds(42)
finetune = Q.build_finetune(
    "{cfg_ft['backbone']}",
    input_shape=(IMG, IMG, 3),
    dropout={cfg_ft.get('dropout') or 0.3},
)
Q.compile_model(finetune, lr={cfg_ft['head_lr']}, label_smoothing={cfg_ft.get('label_smoothing', 0.05)})
print(f"parâmetros totais: {{finetune.count_params():,}} | "
      f"treináveis no estágio 1: {{sum(np.prod(w.shape) for w in finetune.trainable_weights):,}}")
"""))

    cells.append(code(f"""
ckpt_ft = "../exp/{dataset}/notebook_finetune.weights.h5"
tempo_ft = Q.TimeHistory()

# --- Estágio 1: só a cabeça ---
t0 = time.time()
h1 = finetune.fit(train_ds, validation_data=val_ds, epochs={cfg_ft['head_epochs']},
                  class_weight=cw, verbose=2,
                  callbacks=Q.standard_callbacks(ckpt_ft, monitor="val_auc",
                                                 patience={cfg_ft['head_patience']}, reduce_lr=False) + [tempo_ft])

# --- Estágio 2: descongelamento parcial ---
finetune.load_weights(ckpt_ft)
n_tr = Q.unfreeze_last(finetune, {cfg_ft['unfreeze']}, keep_bn_frozen=True)
Q.compile_model(finetune, lr={cfg_ft['ft_lr']}, label_smoothing={cfg_ft.get('label_smoothing', 0.05)}, clipnorm=1.0)
print(f"camadas treináveis do backbone no estágio 2: {{n_tr}}")

h2 = finetune.fit(train_ds, validation_data=val_ds, epochs={cfg_ft['ft_epochs']},
                  class_weight=cw, verbose=2,
                  callbacks=Q.standard_callbacks(ckpt_ft, monitor="val_auc",
                                                 patience={cfg_ft['ft_patience']}) + [tempo_ft])
tempo_total_ft = time.time() - t0
finetune.load_weights(ckpt_ft)     # melhor checkpoint antes do teste

hist_ft = {{k: list(h1.history[k]) + list(h2.history.get(k, [])) for k in h1.history}}
print(f"\\nÉpocas: {{len(tempo_ft.times)}} ({{len(h1.history['loss'])}} + {{len(h2.history['loss'])}}) "
      f"| média {{np.mean(tempo_ft.times):.1f}} s/época | total {{tempo_total_ft:.0f}} s")
"""))

    cells.append(md("""
## 5. Avaliação

Para cada modelo reportamos acurácia em **treino, validação e teste**, AUC-ROC no teste e
matriz de confusão no teste.

Duas decisões que valem explicar:

- **Test-Time Augmentation (TTA):** a predição final é a média das probabilidades sobre a
  imagem original e algumas vistas aumentadas (espelhamentos e pequenas rotações). Como
  essas transformações preservam o rótulo, a média reduz a variância da predição.
- **Limiar de decisão:** em vez de fixar 0,5, escolhemos o limiar que maximiza a acurácia
  **no conjunto de validação**. Com classes desbalanceadas, 0,5 raramente é o ponto ótimo.
  O conjunto de teste nunca participa dessa escolha.
"""))

    cells.append(code("""
res_base = Q.evaluate_all(baseline, data, tta=8)
res_ft   = Q.evaluate_all(finetune, data, tta=8)

linhas = []
for rotulo, r, tempos, total, modelo in [
    ("Baseline (CNN do zero)", res_base, tempo_base.times, tempo_total_base, baseline),
    ("Fine-tuning", res_ft, tempo_ft.times, tempo_total_ft, finetune),
]:
    linhas.append({
        "Modelo": rotulo,
        "Acc. treino": r["train"]["accuracy"],
        "Acc. validação": r["val"]["accuracy"],
        "Acc. teste": r["test"]["accuracy"],
        "AUC-ROC (teste)": r["test"]["auc"],
        "Acc. balanceada (teste)": r["test"]["balanced_accuracy"],
        "Limiar": r["threshold"],
        "Tempo médio/época (s)": float(np.mean(tempos)),
        "Tempo total (s)": total,
        "Parâmetros": modelo.count_params(),
    })
tabela = pd.DataFrame(linhas)
tabela.style.format({c: "{:.3f}" for c in tabela.columns if tabela[c].dtype == float})
"""))

    cells.append(md("""
### 5.1 Curvas de aprendizado (item 6.2)

Acurácia e loss por época, treino e validação no mesmo gráfico. No fine-tuning, o salto
visível no meio da curva marca a transição do estágio 1 para o estágio 2 (descongelamento).
"""))

    cells.append(code("""
R.plot_history(hist_base.history, "Baseline"); plt.show()
R.plot_history(hist_ft, "Fine-tuning"); plt.show()
"""))

    cells.append(md(f"""
### 5.2 Matriz de confusão e ROC no teste (item 6.1)

`class_0` = {c0}; `class_1` = {c1}.
"""))

    cells.append(code(f"""
nomes = {list(TITULOS[dataset][2:])}
for rotulo, r in [("Baseline", res_base), ("Fine-tuning", res_ft)]:
    R.plot_confusion(r["test"]["confusion_matrix"], nomes, f"{{rotulo}} — teste"); plt.show()
    R.plot_roc(data["test"][1], np.array(r["_probs"]["test"]),
               f"{{rotulo}} — ROC (teste)"); plt.show()
    cm = np.array(r["test"]["confusion_matrix"])
    print(f"{{rotulo}}: falsos positivos = {{cm[0,1]}} | falsos negativos = {{cm[1,0]}} "
          f"| sensibilidade = {{r['test']['sensitivity']:.3f}} "
          f"| especificidade = {{r['test']['specificity']:.3f}}")
"""))

    cells.append(md(f"""
## 6. Comparação e discussão

A tabela acima consolida acurácias, AUC-ROC e tempos (item 6.4). Pontos a discutir ao ler
os números deste dataset:

- **Custo × ganho.** O fine-tuning parte de representações visuais já formadas e costuma
  chegar mais alto com menos épocas; em compensação tem muito mais parâmetros e cada época
  custa mais memória. A CNN do zero é mais simples de manter e auditar.
- **Overfitting.** Compare a distância entre as curvas de treino e validação nas duas
  abordagens: a diferença entre acurácia de treino e de teste na tabela mede o mesmo de
  forma resumida.
- **Falsos positivos × falsos negativos.** Em triagem virtual os dois erros têm custos
  diferentes: um falso negativo descarta um composto promissor (custo de oportunidade), um
  falso positivo manda um composto inútil para ensaio (custo de bancada). O limiar de
  decisão é a alavanca que troca um erro pelo outro, e foi calibrado na validação.
- **Piso de comparação.** Acurácia sozinha engana em dados desbalanceados; por isso a
  tabela traz também a acurácia balanceada e a AUC, e a seção 1 imprime o acerto da classe
  majoritária.
"""))

    cells.append(md("""
## 7. Resultados salvos

Os números deste notebook são gravados em `results/notebook_<dataset>.json`, de onde a
tabela comparativa final do projeto é montada — garantindo que a tabela e os notebooks
reportem exatamente os mesmos valores.
"""))

    cells.append(code(f"""
import json, os
os.makedirs("../results", exist_ok=True)
saida = {{
    "dataset": DATASET,
    "img_size": IMG, "crop": CROP, "batch": BATCH, "augment": AUG, "seed": 42,
    "baseline": {{
        "config": {cfg_base!r},
        "metrics": {{k: v for k, v in res_base.items() if k != "_probs"}},
        "probs_test": res_base["_probs"]["test"],
        "history": hist_base.history,
        "epoch_times": tempo_base.times,
        "mean_epoch_time_s": float(np.mean(tempo_base.times)),
        "total_train_time_s": tempo_total_base,
        "n_params": int(baseline.count_params()),
    }},
    "finetune": {{
        "config": {cfg_ft!r},
        "metrics": {{k: v for k, v in res_ft.items() if k != "_probs"}},
        "probs_test": res_ft["_probs"]["test"],
        "history": hist_ft,
        "epoch_times": tempo_ft.times,
        "mean_epoch_time_s": float(np.mean(tempo_ft.times)),
        "total_train_time_s": tempo_total_ft,
        "n_params": int(finetune.count_params()),
    }},
}}
with open(f"../results/notebook_{{DATASET}}.json", "w") as f:
    json.dump(saida, f, indent=2, default=float)
print("resultados salvos em", f"../results/notebook_{{DATASET}}.json")
"""))

    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    return nb


def main():
    out = Q.ROOT / "notebooks"
    out.mkdir(exist_ok=True)
    best = json.load(open(Q.ROOT / "results" / "best_configs.json"))
    for ds, cfgs in best.items():
        nb = build(ds, cfgs["baseline"], cfgs["finetune"])
        path = out / f"{list(TITULOS).index(ds)+1:02d}_{ds}.ipynb"
        with open(path, "w") as f:
            nbf.write(nb, f)
        print("escrito:", path)


if __name__ == "__main__":
    main()
