"""Etapa 2: variantes de entrada, backbones maiores, sementes e ensemble."""

import json
import sys
import time
import traceback

import qsar as Q
import stage2 as S2

ORDER = ["bbbp", "bace_c", "toxicidade"]


def melhor_run(dataset, prefixos=("ref", "screen_", "v_", "big_")):
    rows = [json.loads(l) for l in open(Q.ROOT / "exp" / dataset / "sweep.jsonl")]
    cand = [r for r in rows if any(r["name"].startswith(p) for p in prefixos)]
    return max(cand, key=lambda r: r["score"])["name"]


if __name__ == "__main__":
    Q.enable_gpu_memory_growth()
    for ds in sys.argv[1:] or ORDER:
        print(f"\n{'='*70}\n=== etapa 2: {ds}\n{'='*70}", flush=True)
        bb = S2.best_screen_backbone(ds)
        print(f"[{ds}] backbone da triagem: {bb}", flush=True)
        for nome, fn in [
            ("variants", lambda: S2.variants(ds, bb)),
            ("big", lambda: S2.big_backbones(ds)),
        ]:
            t0 = time.time()
            try:
                fn()
            except Exception:
                traceback.print_exc()
            print(f"[{ds}] {nome} em {time.time()-t0:.0f}s", flush=True)

        melhor = melhor_run(ds)
        print(f"[{ds}] melhor configuração até aqui: {melhor}", flush=True)
        try:
            S2.seeds(ds, melhor)
        except Exception:
            traceback.print_exc()

        # ensemble das melhores execuções por score de validação
        rows = [json.loads(l) for l in open(Q.ROOT / "exp" / ds / "sweep.jsonl")]
        rows = [r for r in rows if not r["name"].startswith("base")]
        rows.sort(key=lambda r: -r["score"])
        for k in (3, 5, 8):
            nomes = [r["name"] for r in rows[:k]]
            if len(nomes) < k:
                continue
            try:
                S2.ensemble(ds, nomes, tag=f"ensemble{k}")
            except Exception:
                traceback.print_exc()
    print("\n[run_stage2] FIM", flush=True)
