"""Teste exploratorio, fora do artigo: w_f simetrico na leitura de pares do MLP.

    w_f^{i→j} = <φ(x_i^(f)) − φ(x_i), φ(x_j) − φ(x_i)>    (o w_f atual: i recebe o valor de j em f)
    w_f^{j→i} = <φ(x_j^(f)) − φ(x_j), φ(x_i) − φ(x_j)>    (j recebe o valor de i em f)
    w_f^sym   = (w_f^{i→j} + w_f^{j→i}) / 2

Mesmos pares, modelos e teste de trocas de `pairs_gram_delta_test.py`. Wilcoxon sobre as bases, Holm nos blocos.

Uso:
    python pairs_wf_sym_test.py
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon

from pairs_gram_delta_test import holm, kernel
from src.attributions import integrated_gradients
from src.data_tabular import DATASETS
from src.pairs import area, order_of, select_pairs, swap_curve, swap_rows
from src.tabular import add_recipe_args, predict_fn, prepare
from tabular_suite import add_reading_args

VARIANTS = ("Δ_f", "w_f", "w_f^{j→i}", "w_f^sym")


def run_one(name, seed, args, device) -> dict:
    d = prepare(name, seed, args, device)
    predict = predict_fn(d.model, device)
    preds = predict(d.X_te)
    rng = np.random.default_rng(seed)  # os mesmos pares de `tabular_differences.py`
    pairs = select_pairs(preds, d.y_te, d.X_te, rng, args.pairs)
    blocks = d.model.block_names
    orng = np.random.default_rng([seed, 7])
    areas = {}
    for i, j in pairs:
        xi, xj, ci, cj = d.X_te[i].astype(np.float64), d.X_te[j].astype(np.float64), int(preds[i]), int(preds[j])
        rows_i = swap_rows(xi, xj)  # [x_j, x_i, x_i^(1..F)]
        rows_j = swap_rows(xj, xi)  # [x_i, x_j, x_j^(1..F)]
        K_i = kernel(d.model, rows_i, rows_i[:2], device, args)  # colunas: j, i
        K_j = kernel(d.model, rows_j, rows_j[:2], device, args)  # colunas: i, j
        ranked = {"|Δx|": np.abs(xj - xi), "IG": integrated_gradients(d.model, xi, xj, ci, cj, device, args.ig_steps)}
        for b in blocks:
            kj, ki = K_i[b][:, 0], K_i[b][:, 1]
            dist = np.sqrt(np.maximum(2.0 - 2.0 * kj, 0.0))
            ranked[f"Δ_f@{b}"] = dist[1] - dist[2:]
            w_ij = kj[2:] - ki[2:] - kj[1] + 1.0
            ki2, kj2 = K_j[b][:, 0], K_j[b][:, 1]
            w_ji = ki2[2:] - kj2[2:] - ki2[1] + 1.0
            ranked[f"w_f@{b}"] = w_ij
            ranked[f"w_f^{{j→i}}@{b}"] = w_ji
            ranked[f"w_f^sym@{b}"] = 0.5 * (w_ij + w_ji)
        for key, score in ranked.items():
            areas.setdefault(key, []).append(area(swap_curve(predict, xi, xj, cj, order_of(score, orng))))
    return {"dataset": name, "seed": seed, "blocks": blocks, "n_pairs": len(pairs),
            "area": {k: float(np.mean(v)) for k, v in areas.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--pairs", type=int, default=100)
    ap.add_argument("--ig-steps", type=int, default=64)
    add_recipe_args(ap)
    add_reading_args(ap)
    ap.add_argument("--out", default="outputs/pairs_wf_sym_test")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    runs = []
    for name in args.datasets:
        for seed in range(args.seeds):
            path = out / "runs" / f"{name}_s{seed}.json"
            if path.exists():
                runs.append(json.loads(path.read_text(encoding="utf-8")))
                continue
            t0 = time.time()
            r = run_one(name, seed, args, device)
            path.write_text(json.dumps(r, indent=1), encoding="utf-8")
            runs.append(r)
            a = r["area"]
            print(f"{name:15s} s{seed} b3: " + " ".join(f"{v} {a[f'{v}@b3']:.3f}" for v in VARIANTS)
                  + f" IG {a['IG']:.3f} ({time.time() - t0:.0f}s)", flush=True)

    blocks = runs[0]["blocks"]
    names = list(dict.fromkeys(r["dataset"] for r in runs))
    per_base = lambda key: np.array([np.mean([r["area"][key] for r in runs if r["dataset"] == n]) for n in names])  # noqa: E731
    L = ["# w_f simétrico no MLP\n",
         f"Área sob a curva de trocas, média entre {len(names)} bases. Diferenças: média, fração das bases em que a "
         "primeira é maior e p de Wilcoxon com Holm nos blocos.\n",
         "| | " + " | ".join(blocks) + " |", "|---|" + "---|" * len(blocks)]
    for v in VARIANTS:
        L.append(f"| {v} | " + " | ".join(f"{per_base(f'{v}@{b}').mean():.3f}" for b in blocks) + " |")
    L.append("| IG (teto) | " + " | ".join(f"{per_base('IG').mean():.3f}" for _ in blocks) + " |")
    L.append("| \\|Δx\\| | " + " | ".join(f"{per_base('|Δx|').mean():.3f}" for _ in blocks) + " |")
    summary = {}
    for a_key, b_key in (("w_f^sym", "w_f"), ("w_f^{j→i}", "w_f"), ("w_f^sym", "IG")):
        diffs, fr, ps = [], [], []
        for b in blocks:
            right = per_base("IG") if b_key == "IG" else per_base(f"{b_key}@{b}")
            dd = per_base(f"{a_key}@{b}") - right
            diffs.append(float(dd.mean()))
            fr.append(float((dd > 0).mean()))
            ps.append(float(wilcoxon(dd).pvalue) if np.any(dd != 0) else 1.0)
        ph = holm(ps)
        summary[f"{a_key} − {b_key}"] = {"diff": diffs, "frac": fr, "p_holm": ph.tolist()}
        L.append(f"| {a_key} − {b_key} | " + " | ".join(f"{dv:+.3f} ({f:.2f}; {p:.3f})" for dv, f, p in zip(diffs, fr, ph)) + " |")
    L.append("")
    (out / "tables.md").write_text("\n".join(L), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"pronto: {out}/")


if __name__ == "__main__":
    main()
