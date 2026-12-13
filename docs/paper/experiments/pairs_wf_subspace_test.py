"""Teste exploratorio, fora do artigo: w_f num subespaco invariante da Gram da amostra (MLP).

Coordenadas de Nystrom z(x) nos autovetores da Gram centrada da amostra (500 objetos), kernel conjunto do bloco.

    w_f^∥(r)  = <z_r(x_i^(f)) − z_r(x_i), z_r(x_j) − z_r(x_i)>       nos r autovetores principais
    w_f^par   = o mesmo restrito as coordenadas em que o par mais difere (maiores |z_j − z_i|, ate 90% de ‖z_j − z_i‖²)

r = Q − 1 e r pela regra de participacao, (Σλ)²/Σλ². w_f^∥(todos) confere a aproximacao de Nystrom.
Mesmos pares e teste de trocas de `pairs_gram_delta_test.py`. Wilcoxon sobre as bases, Holm nos blocos.

Uso:
    python pairs_wf_subspace_test.py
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
from src.data_tabular import DATASETS
from src.pairs import area, order_of, select_pairs, swap_curve, swap_rows
from src.sampling import gram_sample
from src.tabular import add_recipe_args, predict_fn, prepare
from tabular_suite import add_reading_args

VARIANTS = ("w_f", "w_f^∥(Q−1)", "w_f^∥(part)", "w_f^∥(todos)", "w_f^par")


class Nystrom:
    def __init__(self, K: np.ndarray):
        n = len(K)
        self.row_mean, self.all_mean = K.mean(0), K.mean()
        H = np.eye(n) - 1.0 / n
        vals, vecs = np.linalg.eigh(H @ K @ H)
        order = np.argsort(vals)[::-1]
        vals, vecs = vals[order], vecs[:, order]
        keep = vals > 1e-10 * max(vals[0], 1e-300)
        self.vals, self.vecs = vals[keep], vecs[:, keep]
        self.r_part = max(1, int(round(self.vals.sum() ** 2 / (self.vals ** 2).sum())))

    def coords(self, k_x: np.ndarray) -> np.ndarray:
        kc = k_x - k_x.mean(1, keepdims=True) - self.row_mean[None] + self.all_mean
        return kc @ self.vecs / np.sqrt(self.vals)[None]


def proj(z: np.ndarray, cols) -> np.ndarray:
    """z[0] = x_j, z[1] = x_i, z[2:] = x_i^(f). Devolve <z_f − z_i, z_j − z_i> nas colunas `cols`."""
    zz = z[:, cols]
    return (zz[2:] - zz[1][None]) @ (zz[0] - zz[1])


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
    spaces = {b: Nystrom(K_RR[b]) for b in blocks}
    q1 = max(1, d.n_classes - 1)
    orng = np.random.default_rng([seed, 7])
    areas, ranks = {}, {b: [] for b in blocks}
    for i, j in pairs:
        xi, xj, cj = d.X_te[i].astype(np.float64), d.X_te[j].astype(np.float64), int(preds[j])
        rows = swap_rows(xi, xj)  # [x_j, x_i, x_i^(1..F)]
        K_rR = kernel(d.model, rows, R, device, args)
        K_rr = kernel(d.model, rows, rows[:2], device, args)  # colunas: j, i
        ranked = {}
        for b in blocks:
            kj, ki = K_rr[b][:, 0], K_rr[b][:, 1]
            ranked[f"w_f@{b}"] = kj[2:] - ki[2:] - kj[1] + 1.0
            sp = spaces[b]
            z = sp.coords(K_rR[b])
            n = z.shape[1]
            ranked[f"w_f^∥(Q−1)@{b}"] = proj(z, slice(0, min(q1, n)))
            ranked[f"w_f^∥(part)@{b}"] = proj(z, slice(0, min(sp.r_part, n)))
            ranked[f"w_f^∥(todos)@{b}"] = proj(z, slice(0, n))
            dz2 = (z[0] - z[1]) ** 2
            order = np.argsort(dz2)[::-1]
            m = int(np.searchsorted(np.cumsum(dz2[order]), 0.9 * dz2.sum()) + 1)
            ranked[f"w_f^par@{b}"] = proj(z, order[:m])
            ranks[b].append(m)
        for key, score in ranked.items():
            areas.setdefault(key, []).append(area(swap_curve(predict, xi, xj, cj, order_of(score, orng))))
    return {"dataset": name, "seed": seed, "blocks": blocks, "n_pairs": len(pairs),
            "r": {b: {"Q-1": q1, "part": spaces[b].r_part, "all": len(spaces[b].vals),
                      "par_mean": float(np.mean(ranks[b]))} for b in blocks},
            "area": {k: float(np.mean(v)) for k, v in areas.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--pairs", type=int, default=100)
    add_recipe_args(ap)
    add_reading_args(ap)
    ap.add_argument("--out", default="outputs/pairs_wf_subspace_test")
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
                  + f" r_par {r['r']['b3']['par_mean']:.1f} ({time.time() - t0:.0f}s)", flush=True)

    blocks = runs[0]["blocks"]
    names = list(dict.fromkeys(r["dataset"] for r in runs))
    per_base = lambda key: np.array([np.mean([r["area"][key] for r in runs if r["dataset"] == n]) for n in names])  # noqa: E731
    mean_r = lambda b, k: float(np.mean([r["r"][b][k] for r in runs]))  # noqa: E731
    L = ["# w_f num subespaço invariante da Gram (MLP)\n",
         f"Área sob a curva de trocas, média entre {len(names)} bases. Diferenças contra w_f: média, fração das bases "
         "em que a variante é maior e p de Wilcoxon com Holm nos blocos.\n",
         "| | " + " | ".join(blocks) + " |", "|---|" + "---|" * len(blocks)]
    for v in VARIANTS:
        L.append(f"| {v} | " + " | ".join(f"{per_base(f'{v}@{b}').mean():.3f}" for b in blocks) + " |")
    for k, name in (("Q-1", "r = Q−1"), ("part", "r participação"), ("par_mean", "r médio do par"), ("all", "r total")):
        L.append(f"| {name} | " + " | ".join(f"{mean_r(b, k):.1f}" for b in blocks) + " |")
    summary = {}
    for v in VARIANTS[1:]:
        diffs, fr, ps = [], [], []
        for b in blocks:
            dd = per_base(f"{v}@{b}") - per_base(f"w_f@{b}")
            diffs.append(float(dd.mean()))
            fr.append(float((dd > 0).mean()))
            ps.append(float(wilcoxon(dd).pvalue) if np.any(dd != 0) else 1.0)
        ph = holm(ps)
        summary[v] = {"diff": diffs, "frac": fr, "p_holm": ph.tolist()}
        L.append(f"| {v} − w_f | " + " | ".join(f"{dv:+.3f} ({f:.2f}; {p:.3f})" for dv, f, p in zip(diffs, fr, ph)) + " |")
    L.append("")
    (out / "tables.md").write_text("\n".join(L), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"pronto: {out}/")


if __name__ == "__main__":
    main()
