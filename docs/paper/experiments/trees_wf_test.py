"""Teste exploratorio, fora do artigo: w_f contra Δ_f na leitura de pares das arvores e florestas.

Mesmos modelos, pares e geometria de `tree_case_study.py` (ultima profundidade, fontes caminho, folga e
classes). Para cada par,

    Δ_f = d(i, j) − d(i^(f), j)                               (o artigo)
    w_f = k(i^(f), j) − k(i^(f), i) − k(i, j) + 1              (projecao na direcao de j), k = 1 − d²/2

e as mesmas duas no piso (rotulos embaralhados). Referencias recalculadas no mesmo script: SHAP contrastivo
(TreeSHAP exato, o teto nas arvores) e |Δx|. Area sob a curva de trocas; Wilcoxon sobre as 15 bases, Holm nos
dois modelos; o HELOC fica descritivo.

Uso:
    python trees_wf_test.py
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from src import trees as T
from src.data_tabular import DATASETS, load_tabular, split, standardize
from src.pairs import area, order_of, select_pairs, swap_curve, swap_rows

MODELS = ("árvore", "floresta")


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    run = 0.0
    for rank, idx in enumerate(ok[np.argsort(p[ok])]):
        run = max(run, min(1.0, (len(ok) - rank) * p[idx]))
        out[idx] = run
    return out


def scores(geo, xi, xj, ell, shift) -> tuple[np.ndarray, np.ndarray]:
    rows = swap_rows(xi, xj)  # [x_j, x_i, x_i^(1..F)]
    dj = geo.distances(rows[1:], rows[:1], ell, shift=shift)[:, 0]  # d(·, j) para i e cada i^(f)
    di = geo.distances(rows[2:], rows[1:2], ell, shift=shift)[:, 0]  # d(i^(f), i)
    kj, ki = 1.0 - 0.5 * dj ** 2, 1.0 - 0.5 * di ** 2
    return dj[0] - dj[1:], kj[1:] - ki - kj[0] + 1.0


def run_one(name, seed, args) -> dict:
    X, y = load_tabular(name)
    tr, va, te = split(y, seed)
    X_tr, X_va, X_te = X[tr].astype(np.float64), X[va].astype(np.float64), X[te].astype(np.float64)
    _, _, Xs_te = standardize(X[tr], X[va], X[te])
    scale = np.maximum(X_tr.std(0), 1e-6)
    out = {"dataset": name, "seed": seed, "models": {}}
    for kind in MODELS:
        model, floor, _ = T.fit(kind, X_tr, y[tr], X_va, y[va], seed)
        geo, geo_u = T.Geometry(model, scale), T.Geometry(floor, scale)
        preds = model.predict(X_te)
        rng = np.random.default_rng(seed)  # os mesmos pares de `tree_case_study.py`
        source, targets = T.pair_rule(name, preds, y[te])
        pairs = select_pairs(preds, y[te], Xs_te, rng, args.pairs, source, targets)
        orng = np.random.default_rng([seed, 7])
        predict = lambda Z, m=model: m.predict(np.asarray(Z, np.float32))  # noqa: E731
        areas = {}
        for i, j in pairs:
            xi, xj = X_te[i], X_te[j]
            ci, cj = preds[i], preds[j]
            delta, wf = scores(geo, xi, xj, geo.max_depth, args.shift)
            delta_u, wf_u = scores(geo_u, xi, xj, geo_u.max_depth, args.shift)
            ranked = {"Δ_f": delta, "w_f": wf, "piso Δ_f": delta_u, "piso w_f": wf_u,
                      "SHAP contrastivo": T.treeshap_contrastive(model, xi, xj, ci, cj),
                      "|Δx|": np.abs(xj - xi) / scale}
            for key, s in ranked.items():
                areas.setdefault(key, []).append(area(swap_curve(predict, xi, xj, cj, order_of(s, orng))))
        out["models"][kind] = {"n_pairs": len(pairs), "area": {k: float(np.mean(v)) for k, v in areas.items()}}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=[*DATASETS, "heloc"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--pairs", type=int, default=100)
    ap.add_argument("--shift", type=float, default=1.0)
    ap.add_argument("--out", default="outputs/trees_wf_test")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "runs").mkdir(parents=True, exist_ok=True)

    runs = []
    for name in args.datasets:
        for seed in range(args.seeds):
            path = out / "runs" / f"{name}_s{seed}.json"
            if path.exists():
                runs.append(json.loads(path.read_text(encoding="utf-8")))
                continue
            t0 = time.time()
            r = run_one(name, seed, args)
            path.write_text(json.dumps(r, indent=1), encoding="utf-8")
            runs.append(r)
            print(f"{name:15s} s{seed} " + " ".join(
                f"{k}: Δ_f {v['area']['Δ_f']:.3f} w_f {v['area']['w_f']:.3f} SHAP {v['area']['SHAP contrastivo']:.3f}"
                for k, v in r["models"].items()) + f" ({time.time() - t0:.0f}s)", flush=True)

    suite = [r for r in runs if r["dataset"] != "heloc"]
    names = list(dict.fromkeys(r["dataset"] for r in suite))
    keys = ("w_f", "Δ_f", "SHAP contrastivo", "|Δx|", "piso w_f", "piso Δ_f")
    L = [f"# w_f contra Δ_f nas árvores e florestas ({len(names)} bases × {args.seeds} sementes)\n",
         "Área sob a curva de trocas, média entre bases (média entre sementes). Diferenças: média, fração das bases em "
         "que w_f é maior e p de Wilcoxon com Holm nos dois modelos.\n",
         "| | " + " | ".join(MODELS) + " |", "|---|---|---|"]
    per_base = lambda kind, key: np.array([np.mean([r["models"][kind]["area"][key] for r in suite if r["dataset"] == n])  # noqa: E731
                                           for n in names])
    for key in keys:
        L.append(f"| {key.replace('|', chr(92) + '|')} | " + " | ".join(f"{per_base(m, key).mean():.3f}" for m in MODELS) + " |")
    summary = {}
    for ref in ("Δ_f", "SHAP contrastivo", "|Δx|"):
        diffs, fr, ps = [], [], []
        for m in MODELS:
            dd = per_base(m, "w_f") - per_base(m, ref)
            diffs.append(float(dd.mean()))
            fr.append(float((dd > 0).mean()))
            ps.append(float(wilcoxon(dd).pvalue) if np.any(dd != 0) else 1.0)
        ph = holm(ps)
        summary[ref] = {"diff": diffs, "frac": fr, "p_holm": ph.tolist()}
        L.append(f"| w_f − {ref.replace('|', chr(92) + '|')} | "
                 + " | ".join(f"{dv:+.3f} ({f:.2f}; {p:.3f})" for dv, f, p in zip(diffs, fr, ph)) + " |")
    heloc = [r for r in runs if r["dataset"] == "heloc"]
    if heloc:
        L += ["", "## HELOC (descritivo, média entre sementes)\n", "| | " + " | ".join(MODELS) + " |", "|---|---|---|"]
        for key in keys:
            L.append(f"| {key.replace('|', chr(92) + '|')} | "
                     + " | ".join(f"{np.mean([r['models'][m]['area'][key] for r in heloc]):.3f}" for m in MODELS) + " |")
    L.append("")
    (out / "tables.md").write_text("\n".join(L), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"pronto: {out}/")


if __name__ == "__main__":
    main()
