"""Teste exploratorio, fora do artigo: a Gram da amostra dentro da Δ_f da leitura de pares.

Mesma intervencao da Δ_f (i^(f) = i com o atributo f no valor de j, kernel conjunto A, Ω e W de cada bloco),
com tres formas de usar a Gram:

  w_f    projecao do deslocamento na direcao de j:  <φ(i^(f)) − φ(i), φ(j) − φ(i)>
  Δ∥_f   Δ_f nas coordenadas de V_r (r = Q − 1) da Gram da amostra, pela extensao de Nystrom
  Δc_f   variacao da preferencia pela classe de j sobre a de i:
         [k̄_cj(i^(f)) − k̄_ci(i^(f))] − [k̄_cj(i) − k̄_ci(i)], k̄_c = media do kernel com os objetos
         da Gram preditos como c

Mesmos pares de `tabular_differences.py`, mesmo teste de trocas, Wilcoxon sobre as bases com Holm nos blocos.

Uso:
    python pairs_gram_delta_test.py
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon

from src.attributions import integrated_gradients
from src.data_tabular import DATASETS
from src.pairs import area, order_of, select_pairs, swap_curve, swap_rows
from src.sampling import gram_sample
from src.tabular import add_recipe_args, joint_distances, predict_fn, prepare
from tabular_suite import add_reading_args

VARIANTS = ("Δ_f", "w_f", "Δ∥_f", "Δc_f")


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    run = 0.0
    for rank, idx in enumerate(ok[np.argsort(p[ok])]):
        run = max(run, min(1.0, (len(ok) - rank) * p[idx]))
        out[idx] = run
    return out


def kernel(model, X, R, device, args) -> dict:
    """{bloco: (len(X), len(R))} kernel conjunto (diagonal 1): k = 1 − d²/2."""
    return {b: 1.0 - 0.5 * d ** 2 for b, d in joint_distances(model, X, R, device, args.fixed_target, args.shift).items()}


class GramSpace:
    """Coordenadas de Nystrom em V_r e centroides de classe de uma Gram de amostra."""

    def __init__(self, K: np.ndarray, preds: np.ndarray, r: int):
        n = len(K)
        self.row_mean, self.all_mean = K.mean(0), K.mean()
        H = np.eye(n) - 1.0 / n
        vals, vecs = np.linalg.eigh(H @ K @ H)
        top = np.argsort(vals)[::-1][:r]
        keep = vals[top] > 1e-10 * max(vals.max(), 1e-300)
        self.vals, self.vecs = vals[top][keep], vecs[:, top][:, keep]
        self.preds = preds

    def coords(self, k_x: np.ndarray) -> np.ndarray:
        kc = k_x - k_x.mean(1, keepdims=True) - self.row_mean[None] + self.all_mean
        return kc @ self.vecs / np.sqrt(self.vals)[None]

    def centroid(self, k_x: np.ndarray, c: int) -> np.ndarray:
        m = self.preds == c
        return k_x[:, m].mean(1) if m.any() else np.full(len(k_x), np.nan)


def run_one(name, seed, args, device) -> dict:
    d = prepare(name, seed, args, device)
    predict = predict_fn(d.model, device)
    preds = predict(d.X_te)
    rng = np.random.default_rng(seed)  # os mesmos pares de `tabular_differences.py`
    pairs = select_pairs(preds, d.y_te, d.X_te, rng, args.pairs)
    sample = gram_sample(d.y_te, d.n_classes, seed)
    R = d.X_te[sample].astype(np.float64)
    blocks = d.model.block_names
    K_RR = kernel(d.model, R, R, device, args)
    spaces = {b: GramSpace(K_RR[b], preds[sample], max(1, d.n_classes - 1)) for b in blocks}
    orng = np.random.default_rng([seed, 7])
    areas = {}
    for i, j in pairs:
        xi, xj, ci, cj = d.X_te[i].astype(np.float64), d.X_te[j].astype(np.float64), int(preds[i]), int(preds[j])
        rows = swap_rows(xi, xj)  # [x_j, x_i, x_i^(1..F)]
        K_rR = kernel(d.model, rows, R, device, args)
        K_rr = kernel(d.model, rows, rows[:2], device, args)  # colunas: j, i
        ranked = {"|Δx|": np.abs(xj - xi), "IG": integrated_gradients(d.model, xi, xj, ci, cj, device, args.ig_steps)}
        for b in blocks:
            kj, ki = K_rr[b][:, 0], K_rr[b][:, 1]
            dist = np.sqrt(np.maximum(2.0 - 2.0 * kj, 0.0))  # d(·, j)
            ranked[f"Δ_f@{b}"] = dist[1] - dist[2:]
            ranked[f"w_f@{b}"] = kj[2:] - ki[2:] - kj[1] + 1.0
            z = spaces[b].coords(K_rR[b])
            dz = np.linalg.norm(z - z[0][None], axis=1)
            ranked[f"Δ∥_f@{b}"] = dz[1] - dz[2:]
            pref = spaces[b].centroid(K_rR[b], cj) - spaces[b].centroid(K_rR[b], ci)
            ranked[f"Δc_f@{b}"] = pref[2:] - pref[1]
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
    ap.add_argument("--out", default="outputs/pairs_gram_delta_test")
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
    L = ["# A Gram dentro da Δ_f\n",
         f"Área sob a curva de trocas, média entre {len(names)} bases. Nas diferenças contra Δ_f: média, fração das "
         "bases em que a variante é maior e p de Wilcoxon com Holm nos blocos.\n",
         "| | " + " | ".join(blocks) + " |", "|---|" + "---|" * len(blocks)]
    for v in VARIANTS:
        L.append(f"| {v} | " + " | ".join(f"{per_base(f'{v}@{b}').mean():.3f}" for b in blocks) + " |")
    L.append("| IG (teto) | " + " | ".join(f"{per_base('IG').mean():.3f}" for _ in blocks) + " |")
    L.append("| \\|Δx\\| | " + " | ".join(f"{per_base('|Δx|').mean():.3f}" for _ in blocks) + " |")
    summary = {}
    for v in VARIANTS[1:]:
        diffs, fr, ps = [], [], []
        for b in blocks:
            dd = per_base(f"{v}@{b}") - per_base(f"Δ_f@{b}")
            diffs.append(float(dd.mean()))
            fr.append(float((dd > 0).mean()))
            ps.append(float(wilcoxon(dd).pvalue) if np.any(dd != 0) else 1.0)
        ph = holm(ps)
        summary[v] = {"diff": diffs, "frac": fr, "p_holm": ph.tolist()}
        L.append(f"| {v} − Δ_f | " + " | ".join(f"{dv:+.3f} ({f:.2f}; {p:.3f})" for dv, f, p in zip(diffs, fr, ph)) + " |")
    L.append("")
    (out / "tables.md").write_text("\n".join(L), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"pronto: {out}/")


if __name__ == "__main__":
    main()
