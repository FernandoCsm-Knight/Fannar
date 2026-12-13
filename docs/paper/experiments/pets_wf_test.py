"""Teste exploratorio, fora do artigo: projecao w_f na leitura de pares do Pet, contra o metodo atual.

Cada celula f de uma grade 8x8 de A e apagada (cor media) e recebe

    w_f = < φ(A sem f) − φ(A), φ(B) − φ(A) > = k(A sem f, B) − k(A sem f, A) − k(A, B) + 1

na Gram de imagens das suites (fontes A, Ω e W em grade 4x4, alvo fixo). O metodo atual e o mapa "sem
correspondente em B" da Gram cruzada de posicoes (`pets_differences.py`). Os dois mapas sao avaliados no
mesmo teste de delecao da margem logit[c_A] − logit[c_B], nos mesmos pares, cada um tambem contra a terceira
imagem C (especificidade). O centro entra como referencia.

Uso:
    python pets_wf_test.py --seed 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pets_differences import field, pick_pairs, pick_third, predict
from src.cross_pair import separation_curves
from src.data_images import load_images, tensors
from src.level_sets import center_prior
from src.pixel_energy import extract_pixel_sources
from src.train_images import load_or_train, models_from


def image_sources(model, X: torch.Tensor, device, grid: int = 4, target: int = 0) -> dict:
    """{bloco: [p, a, ω]} normalizados, (N, D), com a margem contrastiva da classe fixa."""
    blocks = model.block_names
    store = {}

    def hook(b):
        def fn(_m, _i, out):
            out.retain_grad()
            store[b] = out
        return fn

    handles = [model.get_block(b).register_forward_hook(hook(b)) for b in blocks]
    model.eval()
    try:
        logits = model(X.to(device))
        k = logits.shape[1]
        margin = logits[:, target] - (logits.sum(1) - logits[:, target]) / (k - 1)
        model.zero_grad(set_to_none=True)
        margin.sum().backward()
        out = {}
        for b in blocks:
            a = F.adaptive_avg_pool2d(store[b].detach(), (grid, grid)).flatten(2)
            g = F.adaptive_avg_pool2d(store[b].grad, (grid, grid)).flatten(2)
            W = model.get_block(b).out_conv.weight.detach()
            p = torch.einsum("ncp,cf->nfp", a, W.reshape(W.shape[0], -1))
            out[b] = [u.flatten(1) / u.flatten(1).norm(dim=1, keepdim=True).clamp_min(1e-12) for u in (p, a, g)]
    finally:
        for h in handles:
            h.remove()
        model.zero_grad(set_to_none=True)
    return out


def joint_k(feats: list, ref: int, shift: float = 1.0) -> np.ndarray:
    k = torch.ones(len(feats[0]), device=feats[0].device)
    for u in feats:
        k = k * ((u @ u[ref]) + shift) / (1.0 + shift)
    return k.cpu().numpy()


def wf_maps(model, xa, xb, xc, device, cells: int) -> tuple[dict, dict]:
    """{bloco: mapa (cells, cells)} de w_f contra B e contra C."""
    h, w = xa.shape[-2:]
    sh, sw = h // cells, w // cells
    deleted = []
    for r in range(cells):
        for c in range(cells):
            x = xa.clone()
            x[:, r * sh:(r + 1) * sh, c * sw:(c + 1) * sw] = 0.0  # cor media (entrada normalizada)
            deleted.append(x)
    X = torch.cat([xa[None], xb[None], xc[None], torch.stack(deleted)])
    feats = image_sources(model, X, device)
    mB, mC = {}, {}
    for b, f in feats.items():
        kA, kB, kC = joint_k(f, 0), joint_k(f, 1), joint_k(f, 2)
        mB[b] = (kB[3:] - kA[3:] - kB[0] + 1.0).reshape(cells, cells)
        mC[b] = (kC[3:] - kA[3:] - kC[0] + 1.0).reshape(cells, cells)
    return mB, mC


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pairs", type=int, default=20)
    ap.add_argument("--cells", type=int, default=8)
    ap.add_argument("--max-side", type=int, default=32)
    ap.add_argument("--floor", type=float, default=0.1)
    ap.add_argument("--del-steps", type=int, default=20)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out or f"outputs/pets_wf_test/seed{args.seed}")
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

    rows = {b: [] for b in blocks}
    for n, pair in enumerate(pairs):
        i, j, k = pair["i"], pair["j"], pair["k"]
        ca, cb = int(preds[i]), int(preds[j])
        xa, xb, xc = x_all[i], x_all[j], x_all[k]

        def gap(f):
            return separation_curves(model, xa, xb, f, device, args.del_steps, args.seed, (ca, cb))["gap_margin"]

        wB, wC = wf_maps(model, xa, xb, xc, device, args.cells)
        g_center = gap(center_prior(32, 32))
        for b in blocks:
            cur, *_ = field(src, local[i], local[j], b, device, args)
            cur_c, *_ = field(src, local[i], local[k], b, device, args)
            row = {"role": pair["role"], "wf": gap(wB[b]), "wf_other": gap(wC[b]),
                   "current": gap(cur["no_counterpart_a"]), "current_other": gap(cur_c["no_counterpart_a"]),
                   "center": g_center}
            rows[b].append(row)
        print(f"par {n:2d}: b3 w_f {rows['b3'][-1]['wf']:+.3f} (C {rows['b3'][-1]['wf_other']:+.3f}) "
              f"atual {rows['b3'][-1]['current']:+.3f} (C {rows['b3'][-1]['current_other']:+.3f}) centro {g_center:+.3f}",
              flush=True)

    med = lambda b, key: float(np.median([r[key] for r in rows[b]]))  # noqa: E731
    count = lambda b, a, c: int(sum(r[a] > r[c] for r in rows[b]))  # noqa: E731
    n = len(pairs)
    L = [f"# w_f contra o método atual no Pet, semente {args.seed} ({n} pares, grade {args.cells}x{args.cells})\n",
         "Mediana do gap da margem logit[c_A] − logit[c_B] (maior = o mapa aponta o que sustenta A contra B).\n",
         "| | " + " | ".join(blocks) + " |", "|---|" + "---|" * len(blocks)]
    for key, name in (("wf", "w_f contra B"), ("wf_other", "w_f contra C"), ("current", "atual contra B"),
                      ("current_other", "atual contra C"), ("center", "só o centro")):
        L.append(f"| {name} | " + " | ".join(f"{med(b, key):+.3f}" for b in blocks) + " |")
    L.append("| w_f vence o próprio mapa contra C | " + " | ".join(f"{count(b, 'wf', 'wf_other')}/{n}" for b in blocks) + " |")
    L.append("| atual vence o próprio mapa contra C | " + " | ".join(f"{count(b, 'current', 'current_other')}/{n}" for b in blocks) + " |")
    L.append("| w_f vence o atual | " + " | ".join(f"{count(b, 'wf', 'current')}/{n}" for b in blocks) + " |")
    L.append("| w_f vence o centro | " + " | ".join(f"{count(b, 'wf', 'center')}/{n}" for b in blocks) + " |")
    L += ["", "Critério combinado antes: vencer C em ≥ 15/20 pares na maioria dos blocos, acima do piso e do centro.", ""]
    (out / "tables.md").write_text("\n".join(L), encoding="utf-8")
    (out / "report.json").write_text(json.dumps({"pairs": pairs, "rows": rows}, indent=1, default=float),
                                     encoding="utf-8")
    print(f"pronto: {out}/")


if __name__ == "__main__":
    main()
