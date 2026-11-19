# QSAR por imagens moleculares 3D — Projeto 2 de Aprendizado Profundo

Classificação binária de propriedades moleculares a partir de renderizações 3D
(ball-and-stick, fundo branco), em três datasets: **BACE_C**, **BBBP** e **Toxicidade**.
Para cada dataset foram treinados dois modelos — uma CNN construída do zero e um backbone
pré-treinado na ImageNet com fine-tuning — totalizando os seis modelos exigidos.

Disciplina: Aprendizado Profundo (UNIVASF) · Prof. Rosalvo Neto.

## Entregáveis

| Arquivo | Conteúdo |
|---|---|
| `notebooks/01_bace_c.ipynb` | BACE_C: as duas abordagens, treino, avaliação e discussão |
| `notebooks/02_bbbp.ipynb` | BBBP: idem |
| `notebooks/03_toxicidade.ipynb` | Toxicidade: idem |
| `results/tabela_final.csv` | Tabela comparativa consolidada |
| `results/comparacao_final.png` | Gráfico comparativo por dataset |
| `results/figuras/` | Curvas de aprendizado, matrizes de confusão e ROC de cada modelo |
| `results/best_configs.json` | Configurações vencedoras, escolhidas por validação |
| `exp/` | As 84 execuções da busca de configuração (métricas, histórico, tempos) |

Os notebooks foram **executados de ponta a ponta** e entregues com as saídas. A tabela
final é montada a partir dos JSON que os próprios notebooks gravam
(`results/notebook_<dataset>.json`), de modo que notebooks e tabela não podem divergir.

## Semente aleatória

**SEED = 42**, fixada para `random`, `numpy` e `tensorflow` em todos os experimentos
(`qsar.set_seeds`).

**Ressalva importante sobre reprodutibilidade.** O treino em GPU não é bit-a-bit
determinístico mesmo com semente fixa, porque algumas reduções em kernels cuDNN têm ordem
não determinística. Isso não é teórico: estes notebooks foram executados duas vezes, com a
mesma semente e o mesmo código, e a acurácia de teste variou — por exemplo, a CNN do zero
no BACE_C deu 69,2% numa execução e 58,6% na outra. A tabela abaixo reporta a execução
final, que é a que está salva nos notebooks entregues.

Essa variação, somada à dispersão entre sementes documentada mais adiante, leva a uma
conclusão metodológica que vale mais que qualquer número isolado deste relatório:
**com conjuntos de teste de 103 a 200 imagens, diferenças de poucos pontos percentuais
entre modelos não são evidência de superioridade.** Por isso a análise abaixo se apoia em
AUC e acurácia balanceada, e no ensemble como resultado reprodutível, em vez de na melhor
acurácia obtida.

## Ambiente

```bash
python3.12 -m venv .venv
.venv/bin/pip install "tensorflow[and-cuda]==2.20.0" scikit-learn matplotlib pandas \
    nbformat nbconvert jupyter
```

TensorFlow 2.20 / Keras 3.15, GPU NVIDIA RTX 4050 Laptop (6 GB). O wheel do TensorFlow
2.20 para Python 3.13 falha ao carregar neste ambiente; use 3.12.

## Dados

| Dataset | train | val | test | classe majoritária no teste |
|---|---|---|---|---|
| BACE_C | 1215 | 165 | 133 | 58,6% |
| BBBP | 1625 | 204 | 200 | 80,5% |
| Toxicidade | 829 | 103 | 103 | 67,0% |

A coluna da direita é o acerto de um classificador que sempre responde a classe mais
frequente. É o piso contra o qual qualquer acurácia deve ser lida — e, como se verá, dois
dos três modelos baseline não o superam.

## Protocolo experimental

- **Divisão** train/val/test é a fornecida com os dados, sem alteração.
- **Seleção de configuração** usa exclusivamente a validação (critério: `val_auc + val_acc`).
  O conjunto de teste foi avaliado apenas ao final e **não influenciou nenhuma escolha** —
  nem de arquitetura, nem de hiperparâmetro, nem de limiar de decisão.
- **Comparação justa** entre as duas abordagens de um mesmo dataset: mesmo tamanho de
  entrada, mesma augmentação, mesmo `batch_size`, mesmos callbacks. A normalização difere
  só no exigido por cada modelo (`Rescaling(1/255)` na baseline; `preprocess_input` do
  backbone no fine-tuning), exceção prevista no item 5.4 da especificação.
- **Callbacks obrigatórios**: `EarlyStopping` e `ModelCheckpoint` monitorando **`val_auc`**.
  A escolha da métrica é deliberada: os datasets são desbalanceados (BBBP 75/25,
  Toxicidade 71/29) e a validação tem 103–204 imagens, então `val_accuracy` varia em
  degraus grosseiros e depende do limiar 0,5. A AUC é insensível ao limiar e ao
  desbalanceamento. O melhor checkpoint é recarregado antes da avaliação no teste.
- **Tempos**: callback `TimeHistory` cronometra cada época; reportamos média por época e
  total até a parada por early stopping.

### Busca de configuração

84 execuções no total, em duas etapas, sempre decididas pela validação:

1. **Etapa 1** — 4 configurações da CNN do zero; triagem de 5 backbones
   (MobileNetV2, EfficientNetV2B0, ResNet50V2, DenseNet121, ConvNeXtTiny); refino de 5
   configurações de augmentação/descongelamento/learning rate no backbone vencedor.
2. **Etapa 2** — recorte justo da molécula vs. imagem inteira; resolução 224 vs. 288;
   backbones maiores (EfficientNetV2S, ConvNeXtSmall, ResNet101V2); retreino da melhor
   configuração com 5 sementes; ensembles por média de probabilidades.

Duas hipóteses testadas que valem registro:

- **Recortar a molécula piorou.** Recortar a caixa delimitadora normaliza a escala, mas o
  tamanho aparente da molécula correlaciona com a massa molecular, que é informação
  química real — sobretudo para penetração da barreira hematoencefálica. Normalizar a
  escala joga esse sinal fora.
- **Resolução 288 ajudou na Toxicidade**, dataset em que as moléculas são menores e os
  detalhes (grupos funcionais) ocupam poucos pixels a 224.

## Resultados

### Tabela comparativa final

| Dataset | Modelo | Acc. treino | Acc. val. | Acc. teste | AUC teste | Acc. bal. | s/época | Total (s) | Épocas | Params |
|---|---|---|---|---|---|---|---|---|---|---|
| BACE_C | CNN do zero | 0,632 | 0,691 | 0,586 | 0,655 | 0,597 | 7,5 | 323 | 43 | 1,2 M |
| BACE_C | **Fine-tuning** (EfficientNetV2B0) | 0,717 | 0,739 | **0,752** | **0,790** | **0,716** | 4,3 | 216 | 50 | 5,9 M |
| BBBP | CNN do zero | 0,830 | 0,863 | 0,845 | 0,816 | 0,641 | 8,9 | 589 | 66 | 1,2 M |
| BBBP | **Fine-tuning** (ConvNeXtTiny) | 0,930 | 0,892 | **0,880** | **0,849** | **0,760** | 8,9 | 322 | 36 | 27,8 M |
| Toxicidade | CNN do zero | 0,785 | 0,757 | 0,718 | 0,700 | 0,574 | 8,3 | 382 | 46 | 1,2 M |
| Toxicidade | **Fine-tuning** (ConvNeXtTiny) | 0,862 | 0,786 | **0,738** | **0,785** | **0,648** | 7,1 | 318 | 45 | 27,8 M |

Resultado adicional (fora do escopo obrigatório): ensemble de 5 sementes da configuração
vencedora de fine-tuning — BACE_C 73,7%, BBBP 88,5%, Toxicidade 81,6%.

### Qual abordagem foi mais vantajosa

**O fine-tuning venceu nos três datasets, em todas as métricas, e ainda treinou mais
rápido.** Esse último ponto é contraintuitivo e merece destaque: apesar de ter de 5 a 23
vezes mais parâmetros, o fine-tuning convergiu em menos tempo total em todos os datasets
(216 s contra 323 s no BACE_C; 322 s contra 589 s no BBBP; 318 s contra 382 s na
Toxicidade) e com menor tempo por época nos três. A razão é que o backbone já chega com
detectores de borda, textura e forma prontos: só a adaptação ao domínio precisa ser
aprendida. A CNN do zero gasta a maior parte das suas épocas reconstruindo representações
visuais básicas que a ImageNet já havia fornecido de graça.

**A vantagem é maior onde o problema é mais difícil.** No BACE_C, o dataset com o menor
piso trivial (58,6%), a diferença é de 16,6 pontos de acurácia e 13,5 de AUC. No BBBP,
tarefa mais fácil e com mais dados, a diferença cai para 3,5 pontos de acurácia — mas a
acurácia balanceada salta de 0,641 para 0,760, o que mostra que o ganho real é maior do
que a acurácia sugere. Em conjuntos pequenos — exatamente o caso típico de QSAR, onde cada
rótulo custa um ensaio de laboratório — o pré-treinamento deixa de ser conveniência e
passa a ser o que viabiliza o modelo.

**Overfitting.** O fine-tuning overfita mais, como esperado da sua capacidade: no BBBP
chega a 93,0% de treino contra 88,0% de teste, e na Toxicidade a 86,2% contra 73,8%, uma
distância de 12 pontos. Isso indica que ainda havia margem para mais regularização, embora
augmentação, dropout, early stopping por `val_auc` e congelamento das camadas
`BatchNormalization` já estivessem em uso. A CNN do zero, bem menor, overfita menos — mas
isso não a favorece: ela simplesmente não aprende o suficiente, como mostram as acurácias
balanceadas entre 0,57 e 0,64.

### Falsos positivos e falsos negativos

A acurácia sozinha engana nestes datasets, e as matrizes de confusão mostram por quê.
O limiar de decisão de cada modelo foi calibrado na validação (valores entre 0,03 e 0,66),
nunca fixado em 0,5.

**Toxicidade — o caso mais grave.** A CNN do zero obteve 71,8% de acurácia, acima dos
67,0% do chute trivial, o que à primeira vista parece aceitável. A matriz de confusão
desmente: de 34 compostos tóxicos ela identificou **5**, com especificidade 1,000 e
sensibilidade **0,147**. É um modelo que quase nunca diz "tóxico" — e numa triagem de
segurança esse é o pior erro possível, porque o propósito do ensaio é justamente não
deixar passar o composto perigoso. O fine-tuning subiu para 13 de 34 (sensibilidade 0,382,
especificidade 0,913). Ainda insuficiente para uso real, mas com uma diferença
qualitativa: como a AUC é 0,785, o modelo *ordena* bem os compostos, e basta deslocar o
limiar para ganhar sensibilidade ao custo de falsos positivos — que custam um ensaio
desnecessário, não um composto tóxico liberado.

**BBBP — acurácia alta escondendo viés.** A CNN do zero fez 84,5%, acima do trivial de
80,5%. Mas a especificidade é de **0,308**: ela acerta 157 dos 161 compostos que penetram
a barreira e apenas 12 dos 39 que não penetram. É quase um modelo que responde "penetra"
sempre, e a acurácia alta vem de a classe majoritária dominar o conjunto. O fine-tuning
equilibrou (especificidade 0,564, sensibilidade 0,957), e é por isso que a acurácia
balanceada sobe de 0,641 para 0,760 — um ganho muito maior do que os 3,5 pontos de
acurácia sugerem.

**BACE_C — a maior diferença entre as abordagens.** A CNN do zero praticamente não
aprendeu: 58,6% de acurácia, idêntica ao chute trivial, com sensibilidade 0,655 e
especificidade 0,538 — erra nas duas direções. O fine-tuning acerta 72 dos 78
não-inibidores (especificidade 0,923) e 28 dos 55 inibidores (sensibilidade 0,509). Para
triagem virtual essa assimetria é discutível: um falso positivo manda um composto inútil
para ensaio (custo de bancada), enquanto um falso negativo descarta um candidato
promissor (custo de oportunidade, em geral maior). Se o objetivo for não perder
candidatos, baixar o limiar é o ajuste correto — a AUC de 0,790 indica que há margem para
isso sem degradar demais a precisão.

### Variabilidade entre sementes — uma ressalva metodológica

A mesma configuração, treinada com 5 sementes diferentes, produziu:

| Dataset | média ± desvio | amplitude |
|---|---|---|
| BBBP | 86,6% ± 1,2 | 85,5 – 88,5 |
| Toxicidade | 78,4% ± 4,5 | 71,8 – 81,6 |
| BACE_C | 71,9% ± 4,4 | 66,2 – 76,7 |

No BACE_C e na Toxicidade o desvio chega a 4,5 pontos. Com 103–133 imagens de teste, isso
equivale a 5 ou 6 imagens. A consequência prática é importante para qualquer comparação
feita neste relatório: **diferenças de 1 a 2 pontos entre configurações não são
conclusivas**, são ruído. Por isso as melhores execuções isoladas (76,7% no BACE_C, por
exemplo) não foram adotadas como resultado — elas são o máximo de várias tentativas, e não
se reproduziriam. Os números da tabela final vêm de uma única execução com a semente
documentada, e o ensemble é oferecido como a alternativa reprodutível.

## Estrutura do projeto

```
projeto2_qsar/
├── notebooks/             # entregáveis: um notebook executado por dataset
├── src/
│   ├── qsar.py            # dados, arquiteturas, callbacks, avaliação
│   ├── train.py           # treina um modelo e salva métricas em JSON
│   ├── sweep.py           # busca de configuração (etapa 1)
│   ├── stage2.py          # variantes de entrada, backbones maiores, sementes, ensemble
│   ├── pick_best.py       # seleciona as melhores configurações pela validação
│   ├── make_notebooks.py  # gera os notebooks de entrega
│   ├── final_report.py    # tabela comparativa final e figuras
│   ├── report.py          # funções de gráfico
│   └── status.py          # exporta o CSV do painel de acompanhamento
├── data/3DQuimeraX/       # imagens (train/val/test × class_0/class_1)
├── exp/                   # resultados de cada execução e checkpoints
└── results/               # tabela final, figuras e configurações vencedoras
```

### Reproduzir

```bash
.venv/bin/python src/pick_best.py        # seleciona configurações pela validação
cd notebooks && ../.venv/bin/jupyter nbconvert --to notebook --execute --inplace *.ipynb
.venv/bin/python src/final_report.py     # tabela final e figuras
```

Para refazer a busca completa de configuração (84 execuções, várias horas de GPU):
`./run_pipeline.sh`. A busca é retomável: execuções já concluídas são puladas.

## Conclusão

A hipótese do projeto — de que CNNs conseguem extrair, de imagens de moléculas, padrões
visuais que correlacionam com propriedades físico-químicas — se confirma, mas com
magnitude que depende do endpoint. O fine-tuning supera a classe majoritária por 16,6
pontos no BACE_C, 6,8 na Toxicidade e 7,5 no BBBP, com AUC entre 0,78 e 0,85 nos três —
e os ensembles chegam a 73,7%, 81,6% e 88,5%. São modelos com sinal real, não artefatos de
desbalanceamento: a AUC acima de 0,78 em todos os casos mostra que a ordenação dos
compostos carrega informação, mesmo quando a acurácia no limiar escolhido decepciona.

Ainda assim, nenhum atinge o patamar de 90% de acurácia, e a busca sistemática sugere que
o limite não está na arquitetura: 84 execuções, nove backbones, duas resoluções e duas
estratégias de recorte não romperam o teto. A limitação mais provável é a representação —
uma única projeção 2D de uma estrutura 3D descarta informação conformacional, e a
orientação da câmera é arbitrária. Caminhos naturais seriam múltiplas vistas da mesma
molécula agregadas por voto, representação volumétrica, ou o uso combinado de descritores
tabulares clássicos, que continuam competitivos em QSAR justamente por não depender da
projeção.
