"""Teste exploratorio, fora do artigo: testemunha do MMD entre as regioes de A e de B no Pet.

    s(r) = <Φ(r), μ_B − μ_A> = mean_{q∈R_B} K(r, q) − mean_{p∈R_A} K(r, p),    r ∈ R_A

As regioes sao as posicoes do estado do bloco (pooling ate 16x16). K e o kernel conjunto por posicao,
Π (cos + 1)/2 sobre as fontes A (ativacao), W (metrica W W^T) e Ω (gradiente da margem da predita de cada
imagem). Versao so com A e W tambem. O mapa principal e −s(r) (regioes tipicas de A e sem parecido em B, que
sustentam A contra B); s(r) entra como sinal oposto. Controle: o mesmo com C no lugar de B. Avaliacao: delecao
da margem logit[c_A] − logit[c_B], mesmos pares.

Uso:
    python pets_witness_test.py --seed 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pets_differences import pick_pairs, pick_third, predict
from src.cross_pair import separation_curves
from src.data_images import load_images, tensors
from src.level_sets import center_prior
from src.pixel_energy import extract_pixel_sources
from src.train_images import load_or_train, models_from


def position_sources(src, n, b, max_side=16):
    """[a, w, ω] por posicao, (P, C), normalizados (w na metrica W W^T)."""
    a, g = src.acts[b][n:n + 1].double(), src.grads[b][n:n + 1].double()
    if a.shape[-1] > max_side:
        a, g = F.adaptive_avg_pool2d(a, max_side), F.adaptive_avg_pool2d(g, max_side)
    shape = a.shape[-2:]
    a, g = a[0].flatten(1).T, g[0].flatten(1).T
    L = torch.linalg.cholesky(src.metric[b] + 1e-10 * torch.eye(len(src.metric[b]), dtype=torch.float64))
    w = a @ L
    unit = lambda u: u / u.norm(dim=1, keepdim=True).clamp_min(1e-12)  # noqa: E731
    return [unit(a), unit(w), unit(g)], shape


def kernel(fr, fq, use):
    k = 1.0
    for s in use:
        k = k * ((fr[s] @ fq[s].T) + 1.0) / 2.0
    return k


def witness_maps(src, na, no, blocks):
    out = {"joint": {}, "aw": {}}
    for b in blocks:
        fa, shape = position_sources(src, na, b)
        fo, _ = position_sources(src, no, b)
        for key, use in (("joint", (0, 1, 2)), ("aw", (0, 1))):
            s = kernel(fa, fo, use).mean(1) - kernel(fa, fa, use).mean(1)
            out[key][b] = s.reshape(shape).numpy()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pairs", type=int, default=20)
    ap.add_argument("--del-steps", type=int, default=20)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out or f"outputs/pets_witness_test/seed{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    blob = load_or_train("pets", args.seed)
    data = load_images("pets")
    model, _ = models_from(blob, device)
    test = np.flatnonzero(data["split"] == 1)
    x_all = tensors(data, test, blob["mean"], blob["std"])
    labels = data["labels"][test]
    probs = predict(model, x_all, device)
    preds = probs.argmax(1)
    pairs = pick_pairs(labels, preds, probs, args.pairs, args.seed)
    pick_third(labels, preds, pairs, args.seed)
    involved = sorted({p[key] for p in pairs for key in ("i", "j", "k")})
    local = {g: n for n, g in enumerate(involved)}
    blocks = model.block_names
    src = extract_pixel_sources(model, x_all[involved], labels[involved], blocks, device, 16, "pred")

    variants = {"joint_neg": "−s, fontes A, W e Ω", "joint_pos": "+s, fontes A, W e Ω",
                "aw_neg": "−s, fontes A e W", "aw_pos": "+s, fontes A e W"}
    rows = {b: [] for b in blocks}
    for n, pair in enumerate(pairs):
        i, j, k = pair["i"], pair["j"], pair["k"]
        ca, cb = int(preds[i]), int(preds[j])
        xa, xb = x_all[i], x_all[j]

        def gap(f):
            return separation_curves(model, xa, xb, f, device, args.del_steps, args.seed, (ca, cb))["gap_margin"]

        mB = witness_maps(src, local[i], local[j], blocks)
        mC = witness_maps(src, local[i], local[k], blocks)
        g_center = gap(center_prior(32, 32))
        for b in blocks:
            row = {"role": pair["role"], "center": g_center}
            for rep in ("joint", "aw"):
                for sign, tag in ((-1.0, "neg"), (1.0, "pos")):
                    row[f"{rep}_{tag}"] = gap(sign * mB[rep][b])
                    row[f"{rep}_{tag}_C"] = gap(sign * mC[rep][b])
            rows[b].append(row)
        r = rows["b4"][-1]
        print(f"par {n:2d}: b4 " + " ".join(f"{v} {r[v]:+.3f} (C {r[v + '_C']:+.3f})" for v in variants)
              + f" centro {g_center:+.3f}", flush=True)

    med = lambda b, key: float(np.median([r[key] for r in rows[b]]))  # noqa: E731
    count = lambda b, a, c: int(sum(r[a] > r[c] for r in rows[b]))  # noqa: E731
    n = len(pairs)
    L = [f"# Testemunha do MMD entre regiões de A e de B, Pet, semente {args.seed} ({n} pares)\n",
         "Mediana do gap da margem logit[c_A] − logit[c_B]. Referência do mesmo teste: Grad-CAM contrastivo vence C "
         "em 8, 12, 15, 14, 16, 18, 19 de 20 (stem a b6).\n",
         "| | " + " | ".join(blocks) + " |", "|---|" + "---|" * len(blocks)]
    for v, name in variants.items():
        L.append(f"| {name}, com B | " + " | ".join(f"{med(b, v):+.3f}" for b in blocks) + " |")
        L.append(f"| {name}, com C | " + " | ".join(f"{med(b, v + '_C'):+.3f}" for b in blocks) + " |")
    L.append("| só o centro | " + " | ".join(f"{med(b, 'center'):+.3f}" for b in blocks) + " |")
    L += ["", "| | " + " | ".join(blocks) + " |", "|---|" + "---|" * len(blocks)]
    for v, name in variants.items():
        L.append(f"| {name} vence C | " + " | ".join(f"{count(b, v, v + '_C')}/{n}" for b in blocks) + " |")
        L.append(f"| {name} vence o centro | " + " | ".join(f"{count(b, v, 'center')}/{n}" for b in blocks) + " |")
    L += ["", "Critério: vencer C em ≥ 15/20 pares na maioria dos blocos, acima do centro. Sinal principal: −s.", ""]
    (out / "tables.md").write_text("\n".join(L), encoding="utf-8")
    (out / "report.json").write_text(json.dumps({"pairs": pairs, "rows": rows}, indent=1, default=float),
                                     encoding="utf-8")
    print(f"pronto: {out}/")


if __name__ == "__main__":
    main()
