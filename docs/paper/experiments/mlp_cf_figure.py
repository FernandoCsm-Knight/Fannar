"""Figura de P5: contrafactual do Algoritmo contra o DiCE no optdigits, em que os atributos são pixels.

Refaz, para uma base e uma semente, exatamente a execução de `mlp_counterfactual.py` (mesmo
modelo, mesma amostra, mesmos pares, mesmo alvo μ), guardando os contrafactuais em vez de só as
medidas. Os pares são os primeiros da execução, sem olhar os resultados.

Uso:
    python mlp_cf_figure.py --dataset optdigits --seed 0 --show 6
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from mlp_counterfactual import VARIANTS
from src import theme as T
from src.attributions import TorchClassifier, build_dice, dice_counterfactuals
from src.data_tabular import load_tabular, split
from src.pairs import CountingPredict, counterfactual, representation_gain, select_pairs
from src.sampling import gram_sample
from src.tabular import add_recipe_args, joint_distances, prepare, predict_fn, representations

T.use()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402


def run(args, device):
    d = prepare(args.dataset, args.seed, args, device)
    X, y = load_tabular(args.dataset)
    tr, _, _ = split(y, args.seed)
    mean, std = X[tr].mean(0), np.maximum(X[tr].std(0), 1e-6)
    raw = lambda z: z * std + mean  # noqa: E731
    base_predict = predict_fn(d.model, device)
    preds, preds_tr = base_predict(d.X_te), base_predict(d.X_tr)
    rng = np.random.default_rng(args.seed)
    F = d.X_te.shape[1]
    sample = gram_sample(d.y_te, d.n_classes, args.seed)
    mode, keys = VARIANTS["sequencial"]
    # a mesma sequencia de chamadas ao rng da execucao original: todas as variantes, em ordem
    ref_all = {k: representations(d.model, d.X_te[sample], device, args.block, args.fixed_target, k)
               for _, k in VARIANTS.values() if k is not None}
    dice = build_dice(TorchClassifier(d.model, device), d.X_tr, d.y_tr, args.seed)
    out = []
    for i, j in select_pairs(preds, d.y_te, d.X_te, rng, args.pairs)[: args.show]:
        xi, ci, cj = d.X_te[i].astype(np.float64), int(preds[i]), int(preds[j])
        pool = np.flatnonzero(preds == cj)
        dist = joint_distances(d.model, xi[None], d.X_te[pool], device, args.fixed_target, args.shift,
                               [args.block])[args.block][0]
        S_ = d.X_te[pool[np.argsort(dist)[: args.k_target]]].astype(np.float64)
        mu = S_.mean(0)
        in_class = preds[sample] == cj
        rec = {"xi": raw(xi), "xj": raw(d.X_te[j]), "ci": ci, "cj": cj}
        for label, (m, k) in VARIANTS.items():  # roda todas para manter o rng identico
            if args.only_ours and label != "sequencial":
                continue
            predict = CountingPredict(base_predict)
            ref = None
            if k is not None:
                ref = ({kk: v[in_class] for kk, v in ref_all[k].items()} if in_class.any() else
                       representations(d.model, S_, device, args.block, args.fixed_target, k))

            def gain(x, cand, k=k, ref=ref):
                if k is None:
                    with torch.no_grad():
                        z = d.model(torch.from_numpy(np.concatenate([x[None], cand]).astype(np.float32)).to(device))
                        mm = (z[:, cj] - z[:, ci]).double().cpu().numpy()
                    return mm[1:] - mm[0]
                u = representations(d.model, np.concatenate([x[None], cand]), device, args.block,
                                    args.fixed_target, k)
                return representation_gain({kk: v[:1] for kk, v in u.items()}, {kk: v[1:] for kk, v in u.items()},
                                           ref, args.shift)

            x, _, valid = counterfactual(predict, xi, mu, cj, range(F), m, rng, gain)
            if label == "sequencial":
                rec["ours"], rec["ours_valid"] = raw(x), bool(valid)
                rec["ours_n"] = int((np.abs(x - xi) > 1e-9).sum())
        cfs = dice_counterfactuals(dice, xi, cj, args.dice_cfs, timeout=args.dice_timeout)
        ok = [c for c in cfs if base_predict(c[None])[0] == cj]
        if ok:
            best = min(ok, key=lambda c: ((np.abs(c - xi) > 1e-9).sum(), np.abs(c - xi).sum()))
            rec["dice"], rec["dice_n"] = raw(best), int((np.abs(best - xi) > 1e-9).sum())
        else:
            rec["dice"], rec["dice_n"] = None, 0
        print(f"par {i}->{j}: {ci}->{cj} método {rec['ours_n']} ({rec['ours_valid']}) DiCE {rec['dice_n']}")
        out.append(rec)
    return out


VMAX = 16.0


def _side(v):
    return int(round(np.sqrt(v.size)))


def digit(ax, v, vmax=None):
    vmax = vmax or VMAX
    n = _side(v)
    ax.imshow(np.clip(v, 0, vmax).reshape(n, n), cmap="gray_r", vmin=0, vmax=vmax, interpolation="nearest")
    T.bare(ax)


def delta(ax, v, ref, vmax=None):
    vmax = vmax or VMAX
    n = _side(v)
    dd = (v - ref).reshape(n, n)
    dd = np.where(np.abs(dd) < 1e-6, np.nan, dd)
    ax.imshow(np.clip(ref, 0, vmax).reshape(n, n), cmap="gray_r", vmin=0, vmax=vmax * 2.5, interpolation="nearest")
    ax.imshow(dd, cmap="RdBu_r", norm=TwoSlopeNorm(0, -vmax, vmax), interpolation="nearest")
    T.bare(ax)


def tag(ax, text):
    ax.text(0.96, 0.04, text, transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color=T.INK,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))


def figure(recs, path):
    cols = ["$x_i$", "$x_j$", "contrafactual\n(método)", "alterações\n(método)", "contrafactual\n(DiCE)",
            "alterações\n(DiCE)"]
    n = len(recs)
    w = T.WIDTH["full"]
    panel = w / (len(cols) + 0.5)
    fig, axes = plt.subplots(n, len(cols), figsize=(w, panel * n + 0.45), squeeze=False,
                             gridspec_kw=dict(wspace=0.06, hspace=0.06, left=0.07, right=0.995,
                                              top=1 - 0.42 / (panel * n + 0.45), bottom=0.005))
    for r_, r in enumerate(recs):
        ax = axes[r_]
        digit(ax[0], r["xi"])
        digit(ax[1], r["xj"])
        digit(ax[2], r["ours"])
        delta(ax[3], r["ours"], r["xi"])
        tag(ax[3], f"{r['ours_n']} pixels" + ("" if r["ours_valid"] else ", inválido"))
        if r["dice"] is not None:
            digit(ax[4], r["dice"])
            delta(ax[5], r["dice"], r["xi"])
            tag(ax[5], f"{r['dice_n']} pixels")
        else:
            for k in (4, 5):
                ax[k].axis("off")
            ax[4].text(0.5, 0.5, "não encontrado", ha="center", va="center", fontsize=7.0,
                       transform=ax[4].transAxes)
        ax[0].set_ylabel(f"{r['ci']} → {r['cj']}", fontsize=7.5)
    for k, lab in enumerate(cols):
        axes[0, k].set_title(lab, fontsize=7.0)
    T.save(fig, path)


MOVED = T.PALETTE[1]


def stroke(ax, v, color=T.INK, lw=1.6, alpha=1.0, ms=3.0):
    p = np.clip(v, 0, 100).reshape(8, 2)
    ax.plot(p[:, 0], p[:, 1], "-o", color=color, lw=lw, ms=ms, alpha=alpha, solid_capstyle="round")
    ax.plot(p[0, 0], p[0, 1], "o", color=color, ms=ms + 2.0, alpha=alpha, mfc="white", mew=1.0)  # início


def stroke_panel(ax, v):
    stroke(ax, v)
    _frame(ax)


def cf_panel(ax, xi, cf):
    """x_i em cinza, contrafactual em preto, e setas nos pontos que se moveram."""
    stroke(ax, xi, color="0.75", lw=1.2, ms=2.5)
    stroke(ax, cf)
    a, b = np.clip(xi, 0, 100).reshape(8, 2), np.clip(cf, 0, 100).reshape(8, 2)
    for p, q in zip(a, b):
        if np.hypot(*(q - p)) > 0.5:
            ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=MOVED, lw=1.0,
                                                            shrinkA=0, shrinkB=2, mutation_scale=7))
    _frame(ax)


def _frame(ax):
    ax.set_xlim(-8, 108)
    ax.set_ylim(-8, 108)
    ax.set_aspect("equal")
    T.bare(ax)


def figure_strokes(recs, path):
    cols = ["$x_i$", "$x_j$", "contrafactual (método)", "contrafactual (DiCE)"]
    n = len(recs)
    w = T.WIDTH["wide"]
    panel = w / (len(cols) + 0.3)
    fig, axes = plt.subplots(n, len(cols), figsize=(w, panel * n * 1.12 + 0.3), squeeze=False,
                             gridspec_kw=dict(wspace=0.05, hspace=0.16, left=0.06, right=0.995,
                                              top=1 - 0.24 / (panel * n * 1.12 + 0.3), bottom=0.035))
    for r_, r in enumerate(recs):
        ax = axes[r_]
        stroke_panel(ax[0], r["xi"])
        stroke_panel(ax[1], r["xj"])
        cf_panel(ax[2], r["xi"], r["ours"])
        ax[2].set_xlabel(f"{r['ours_n']} de 16 coordenadas" + ("" if r["ours_valid"] else ", inválido"), fontsize=7.0, labelpad=1.5)
        if r["dice"] is not None:
            cf_panel(ax[3], r["xi"], r["dice"])
            ax[3].set_xlabel(f"{r['dice_n']} de 16 coordenadas", fontsize=7.0, labelpad=1.5)
        else:
            ax[3].axis("off")
        ax[0].set_ylabel(f"{r['ci']} → {r['cj']}", fontsize=7.5)
    for k, lab in enumerate(cols):
        axes[0, k].set_title(lab, fontsize=7.5)
    T.save(fig, path)


def main() -> None:
    from tabular_suite import add_reading_args
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="optdigits")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pairs", type=int, default=100)
    ap.add_argument("--show", type=int, default=4)
    ap.add_argument("--block", default="b3")
    ap.add_argument("--k-target", type=int, default=5)
    ap.add_argument("--dice-cfs", type=int, default=5)
    ap.add_argument("--dice-timeout", type=float, default=60)
    ap.add_argument("--out", default="../figs/res_contrafactual_optdigits.pdf")
    ap.add_argument("--only-ours", action="store_true", help="so a variante sequencial (bases sem execucao original)")
    ap.add_argument("--vmax", type=float, default=16.0)
    add_recipe_args(ap)
    add_reading_args(ap)
    args = ap.parse_args()
    import pickle
    global VMAX
    VMAX = args.vmax
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = Path(f"outputs/mlp_cf_figure/{args.dataset}_s{args.seed}_{args.show}.pkl")
    if cache.exists():
        recs = pickle.loads(cache.read_bytes())
    else:
        recs = run(args, device)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(pickle.dumps(recs))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    (figure_strokes if args.dataset == "pendigits" else figure)(recs, args.out)
    print("pronto:", args.out)


if __name__ == "__main__":
    main()
