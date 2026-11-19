"""Executa todas as varreduras (baseline + triagem de backbones + refino)."""

import sys, time, traceback
import qsar as Q
import sweep as S

ORDER = ["bbbp", "bace_c", "toxicidade"]

if __name__ == "__main__":
    Q.enable_gpu_memory_growth()
    datasets = sys.argv[1:] or ORDER
    for ds in datasets:
        print(f"\n{'='*70}\n=== {ds}\n{'='*70}", flush=True)
        for stage, fn in [("baseline", lambda: S.baseline_sweep(ds)),
                          ("screen", lambda: S.screen(ds))]:
            t0 = time.time()
            try:
                fn()
            except Exception:
                traceback.print_exc()
            print(f"[{ds}] {stage} concluído em {time.time()-t0:.0f}s", flush=True)
        # refino no melhor backbone da triagem
        import json
        rows = [json.loads(l) for l in open(Q.ROOT / "exp" / ds / "sweep.jsonl")]
        best = max((r for r in rows if r["name"].startswith("screen_")),
                   key=lambda r: r["score"])
        bb = best["name"].replace("screen_", "")
        print(f"[{ds}] melhor backbone na triagem: {bb} (score {best['score']:.3f})", flush=True)
        t0 = time.time()
        try:
            S.refine(ds, bb)
        except Exception:
            traceback.print_exc()
        print(f"[{ds}] refine concluído em {time.time()-t0:.0f}s", flush=True)
    print("\n[run_all] FIM", flush=True)
