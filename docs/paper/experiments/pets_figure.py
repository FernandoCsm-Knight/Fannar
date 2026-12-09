"""Figuras de P4 no Oxford-IIIT Pet: campo de energia da conjunta contra o Grad-CAM.

Duas figuras, com o modelo e a amostra de `pets_regions.py` (semente 0, três imagens por raça):

  res_campo_pet       um bloco, uma coluna por imagem: foto com o contorno do animal, campo de
                      energia, Grad-CAM, faixas de distância a s0 e os 5% mais próximos de s0.
                      Em cada mapa, a fração da energia dentro do animal.
  res_campo_blocos    duas imagens, campo e Grad-CAM do stem a b6.

Escolha das imagens, sem olhar os mapas: quatro acertos igualmente espaçados na amostra e os
dois primeiros erros.

Uso:
    python pets_figure.py --seed 0 --block b3
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from matplotlib.colors import LogNorm, PowerNorm
from scipy.ndimage import zoom

from src import theme as T
from src.data_images import load_images, tensors
from src.level_sets import image_gram, mask_to_grid, readout
from src.pixel_energy import compute_maps, extract_pixel_sources
from src.sampling import gram_sample
from src.train_images import load_or_train, models_from

T.use()
import matplotlib.pyplot as plt  # noqa: E402

GAMMA = 0.5
SCALE = "log"  # "log" ou "power"
LOG_DECADES = 2.5  # faixa exibida: do maximo a max / 10^LOG_DECADES
ERR = "#c0392b"
STAR = T.PALETTE[1]


def up(m: np.ndarray, size: int, order: int = 0) -> np.ndarray:
    return zoom(m, (size / m.shape[0], size / m.shape[1]), order=order)


def inside(field: np.ndarray, mask_grid: np.ndarray) -> float:
    f = np.maximum(np.nan_to_num(field), 0.0)
    return float((f * mask_grid).sum() / max(f.sum(), 1e-300))


def gray(ax, img):
    ax.imshow(img.mean(-1), cmap="gray", vmin=0, vmax=255, alpha=0.5)


def field_panel(ax, img, field, frac=None):
    gray(ax, img)
    f = np.nan_to_num(field)
    if f.max() > f.min():
        if SCALE == "log":
            f = np.maximum(f, 0.0) / f.max()
            lo = 10.0 ** -LOG_DECADES
            norm = LogNorm(vmin=lo, vmax=1.0)
            f = np.clip(f, lo, 1.0)
        else:
            f = (f - f.min()) / (f.max() - f.min())
            norm = PowerNorm(GAMMA, vmin=0, vmax=1)
        ax.imshow(up(f, img.shape[0]), cmap=T.SEQ, norm=norm, alpha=0.8, interpolation="nearest")
    if frac is not None:
        ax.text(0.97, 0.04, f"{frac:.2f}".replace(".", ","), transform=ax.transAxes, ha="right",
                va="bottom", fontsize=6.5, color=T.INK,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))
    T.bare(ax)


def star(ax, ref, grid, size):
    (r, c), (h, w) = ref, grid
    ax.plot((c + 0.5) * size / w - 0.5, (r + 0.5) * size / h - 0.5, marker="*", ms=8, color=STAR,
            markeredgecolor="white", markeredgewidth=0.6)


def bands_panel(ax, img, p, ref, n_bands=6):
    size = img.shape[0]
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bands + 1)[1:-1]))
    band = np.digitize(p, edges)
    gray(ax, img)
    ax.imshow(up(band.astype(float), size), cmap=T.SEQ.resampled(len(edges) + 1).reversed(),
              vmin=-0.5, vmax=len(edges) + 0.5, alpha=0.75, interpolation="nearest")
    star(ax, ref, p.shape, size)
    T.bare(ax)


def knn_panel(ax, img, knn, ref):
    size = img.shape[0]
    ax.imshow(img.mean(-1), cmap="gray", vmin=0, vmax=255, alpha=0.6)
    m = up(knn.astype(float), size)
    ax.imshow(np.ma.masked_where(m < 0.5, m), cmap=T.SEQ, vmin=0, vmax=1, alpha=0.9, interpolation="nearest")
    star(ax, ref, knn.shape, size)
    T.bare(ax)


def mark_error(ax):
    for s in ax.spines.values():
        s.set_color(ERR)
        s.set_linewidth(1.4)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-class", type=int, default=3)
    ap.add_argument("--block", default="b3")
    ap.add_argument("--correct", type=int, default=4)
    ap.add_argument("--errors", type=int, default=2)
    ap.add_argument("--out", default="../figs")
    ap.add_argument("--scale", default="log", choices=["log", "power"])
    ap.add_argument("--decades", type=float, default=2.5)
    args = ap.parse_args()
    global SCALE, LOG_DECADES
    SCALE, LOG_DECADES = args.scale, args.decades

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob = load_or_train("pets", args.seed)
    data = load_images("pets")
    model, _ = models_from(blob, device)
    test = np.flatnonzero(data["split"] == 1)
    n_classes = len(data["classes"])
    idx = test[gram_sample(data["labels"][test], n_classes, args.seed, args.per_class * n_classes)]
    labels, images, masks = data["labels"][idx], data["images"][idx], data["masks"][idx]
    x = tensors(data, idx, blob["mean"], blob["std"])
    blocks = model.block_names
    classes = [str(c).replace("_", " ") for c in data["classes"]]

    src = extract_pixel_sources(model, x, labels, blocks, device, 37, "pred")
    preds = src.preds
    ok = np.flatnonzero(preds == labels)
    bad = np.flatnonzero(preds != labels)
    chosen = list(ok[np.linspace(0, len(ok) - 1, args.correct).round().astype(int)]) + list(bad[: args.errors])
    print("imagens:", chosen, "acurácia na amostra", (preds == labels).mean())

    sub = type(src)(blocks=src.blocks, acts={b: v[chosen] for b, v in src.acts.items()},
                    grads={b: v[chosen] for b, v in src.grads.items()}, metric=src.metric,
                    labels=labels[chosen], preds=preds[chosen], logits=src.logits[chosen],
                    target=src.target[chosen])
    res = compute_maps(sub, device, ("joint",), gpu_mb=1500.0, max_side=32)
    imgs, msk = images[chosen], masks[chosen]

    def title(k):
        i = chosen[k]
        if preds[i] == labels[i]:
            return classes[labels[i]], T.INK
        return f"{classes[labels[i]]}\n→ {classes[preds[i]]}", ERR

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # figura 1: um bloco, uma coluna por imagem
    b = args.block
    rows = ["foto", "campo de energia", "Grad-CAM", "faixas de\ndistância a $s_0$", "5% mais\npróximos de $s_0$"]
    n = len(chosen)
    fig, axes = T.grid(len(rows), n, width="full", height=1.12 * len(rows) + 0.35)
    for k in range(n):
        img = imgs[k]
        r = readout(*image_gram(sub, k, b, device, 32))
        field, cam = res["maps"]["joint"][b][k], res["gradcam"][b][k]
        mg = mask_to_grid(msk[k], *field.shape)
        axes[0, k].imshow(img)
        axes[0, k].contour(msk[k], levels=[0.5], colors=[STAR], linewidths=0.8)
        T.bare(axes[0, k])
        field_panel(axes[1, k], img, field, inside(field, mg))
        field_panel(axes[2, k], img, cam, inside(cam, mask_to_grid(msk[k], *cam.shape)))
        bands_panel(axes[3, k], img, r["p0"], r["s0"])
        knn_panel(axes[4, k], img, r["knn"], r["s0"])
        t, color = title(k)
        axes[0, k].set_title(t, fontsize=7.0, color=color)
        if color == ERR:
            for row in range(len(rows)):
                mark_error(axes[row, k])
    for row, lab in enumerate(rows):
        axes[row, 0].set_ylabel(lab, fontsize=7.0)
    fig.tight_layout(pad=0.2, w_pad=0.25, h_pad=0.25)
    T.save(fig, out / "res_campo_pet.pdf")

    # figura 2: campo e Grad-CAM ao longo dos blocos, duas imagens
    # as duas imagens corretas em que o animal ocupa a menor fração da foto: nelas a fração
    # dentro da máscara discrimina (com o animal ocupando a foto toda, qualquer mapa acerta)
    n_ok = n - args.errors
    pick = sorted(sorted(range(n_ok), key=lambda k: msk[k].mean())[:2])
    ncol = 1 + len(blocks)
    wfig = T.WIDTH["full"]
    panel = wfig / (ncol + 0.35)
    fig, axes = plt.subplots(2 * len(pick), ncol, figsize=(wfig, panel * 2 * len(pick) + 0.25),
                             squeeze=False, gridspec_kw=dict(wspace=0.06, hspace=0.06,
                                                             left=0.035, right=0.965, top=0.94, bottom=0.01))
    for p, k in enumerate(pick):
        img = imgs[k]
        for j, b in enumerate(blocks):
            field, cam = res["maps"]["joint"][b][k], res["gradcam"][b][k]
            field_panel(axes[2 * p, j + 1], img, field, inside(field, mask_to_grid(msk[k], *field.shape)))
            field_panel(axes[2 * p + 1, j + 1], img, cam, inside(cam, mask_to_grid(msk[k], *cam.shape)))
            if p == 0:
                axes[0, j + 1].set_title(b, fontsize=7.5, family="monospace")
        for q, lab in ((0, "campo de\nenergia"), (1, "Grad-CAM")):
            ax = axes[2 * p + q, 0]
            if q == 0:
                ax.imshow(img)
                ax.contour(msk[k], levels=[0.5], colors=[STAR], linewidths=0.8)
                T.bare(ax)
            else:
                ax.axis("off")
            last = axes[2 * p + q, -1]
            last.yaxis.set_label_position("right")
            last.set_ylabel(lab, fontsize=7.0, rotation=270, va="bottom")
        axes[2 * p, 0].set_ylabel(title(k)[0], fontsize=7.0)
    axes[0, 0].set_title("foto", fontsize=7.5)
    T.save(fig, out / "res_campo_blocos_pet.pdf")
    print("pronto:", out)


if __name__ == "__main__":
    main()
