"""Seleciona, POR VALIDAÇÃO, a melhor configuração de cada abordagem em cada dataset.

O conjunto de teste não participa da escolha. Para garantir a comparação justa
exigida pela especificação, a CNN do zero herda o tamanho de entrada e o
batch_size da configuração vencedora de fine-tuning do mesmo dataset.
"""

from __future__ import annotations

import json
from pathlib import Path

import qsar as Q


def score(r):
    return r["val_auc"] + r["val_acc"]


def main():
    best = {}
    for ds in ["bace_c", "bbbp", "toxicidade"]:
        rows = [json.loads(l) for l in open(Q.ROOT / "exp" / ds / "sweep.jsonl")]
        base = max([r for r in rows if r["name"].startswith("base")], key=score)
        ft = max([r for r in rows if not r["name"].startswith("base")], key=score)

        cfg_base = json.load(open(Q.ROOT / "exp" / ds / f"{base['name']}.json"))["config"]
        cfg_ft = json.load(open(Q.ROOT / "exp" / ds / f"{ft['name']}.json"))["config"]

        # execuções antigas não gravavam img_size/crop: o padrão era 224 sem recorte
        for c in (cfg_base, cfg_ft):
            c.setdefault("img_size", 224)
            c.setdefault("crop", 0)
            c.setdefault("batch", 32)
        # comparação justa: mesma entrada e mesmo batch nas duas abordagens
        cfg_base["img_size"] = cfg_ft["img_size"]
        cfg_base["crop"] = cfg_ft["crop"]
        cfg_base["batch"] = cfg_ft["batch"]

        best[ds] = {"baseline": cfg_base, "finetune": cfg_ft,
                    "origem": {"baseline": base["name"], "finetune": ft["name"]}}
        print(f"{ds:12s} baseline={base['name']:24s} (val {base['val_acc']:.3f}) | "
              f"finetune={ft['name']:28s} (val {ft['val_acc']:.3f}) | "
              f"entrada {cfg_ft['img_size']}px batch {cfg_ft['batch']}")

    out = Q.ROOT / "results" / "best_configs.json"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w") as f:
        json.dump(best, f, indent=2)
    print("->", out)


if __name__ == "__main__":
    main()
