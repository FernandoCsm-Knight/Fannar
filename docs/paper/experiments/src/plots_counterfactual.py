"""Figura do contrafactual no MLP (`mlp_counterfactual.py`): as variantes do Algoritmo por medida.

Um painel por medida, as variantes nas linhas. Pontos cinza: as bases (media entre sementes);
marcador cheio: a media entre as bases, com IC 95% por bootstrap. Validade e fracao dos atributos
alterados em valor absoluto; L1, plausibilidade e avaliacoes como razao a variante sequencial (o
Algoritmo), em escala log, porque a escala dessas medidas muda de uma base para outra; a linha
tracejada marca o sequencial (razao 1). Setas: o sentido em que a medida melhora.

Uso:
    python -m src.plots_counterfactual outputs/mlp_counterfactual
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import theme as T

import matplotlib.pyplot as plt  # noqa: E402  (depois do tema)
from matplotlib.ticker import FixedLocator, LogLocator, NullLocator  # noqa: E402

OURS = "sequencial"
PANELS = (  # (chave, titulo, razao ao sequencial?)
    ("valid", "validade $\\uparrow$", False),
    ("frac_changed", "atributos alterados\n(fração de $F$) $\\downarrow$", False),
    ("l1", "L1 padronizada\n(razão) $\\downarrow$", True),
    ("plausibility", "plausibilidade\n(razão) $\\downarrow$", True),
    ("evaluations", "avaliações do modelo\n(razão) $\\downarrow$", True),
)


def per_base(runs: list[dict], n_features: dict[str, int]) -> dict:
    """{medida: {variante: {base: valor}}}: media entre sementes das medias por par (as medidas alem
    da validade, so sobre os contrafactuais validos, como em `mlp_counterfactual.py`)."""
    acc = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in runs:
        F = n_features[r["dataset"]]
        for variant in r["pairs"][0]["variants"]:
            ms = [p["variants"][variant] for p in r["pairs"]]
            ok = [m for m in ms if m["valid"]]
            acc["valid"][variant][r["dataset"]].append(np.mean([m["valid"] for m in ms]))
            if ok:
                acc["frac_changed"][variant][r["dataset"]].append(np.mean([m["n_changed"] for m in ok]) / F)
                for key in ("l1", "plausibility", "evaluations"):
                    acc[key][variant][r["dataset"]].append(np.mean([m[key] for m in ok]))
    return {k: {v: {b: float(np.mean(x)) for b, x in bases.items()} for v, bases in vs.items()}
            for k, vs in acc.items()}


def _bootstrap(x: np.ndarray, reps: int = 5000, seed: int = 0, log: bool = False) -> tuple[float, float, float]:
    x = np.log(x) if log else x
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(reps, len(x))).mean(1)
    m, lo, hi = x.mean(), *np.percentile(means, [2.5, 97.5])
    return (np.exp(m), np.exp(lo), np.exp(hi)) if log else (m, lo, hi)


def plot(runs: list[dict], n_features: dict[str, int], path: Path) -> None:
    T.use()
    data = per_base(runs, n_features)
    variants = list(runs[0]["pairs"][0]["variants"])
    accent = T.PALETTE[0]
    fig, axes = plt.subplots(1, len(PANELS), figsize=(T.WIDTH["full"], 2.1), sharey=True)
    rows = np.arange(len(variants))[::-1]
    rng = np.random.default_rng(0)
    for ax, (key, title, ratio) in zip(axes, PANELS):
        for y, v in zip(rows, variants):
            bases = sorted(set(data[key][v]) & (set(data[key][OURS]) if ratio else set(data[key][v])))
            if ratio and v == OURS:
                continue
            x = np.array([data[key][v][b] / (data[key][OURS][b] if ratio else 1.0) for b in bases])
            x = x[np.isfinite(x) & ((x > 0) if ratio else True)]
            if not len(x):
                continue
            jitter = rng.uniform(-0.16, 0.16, len(x))
            ax.scatter(x, y + jitter, s=7, color=T.INK_FAINT, alpha=0.45, linewidths=0, zorder=2)
            m, lo, hi = _bootstrap(x, log=ratio)
            color = accent if v == OURS else T.INK
            ax.plot([lo, hi], [y, y], color=color, lw=1.6, solid_capstyle="round", zorder=3)
            ax.plot([m], [y], marker="o", ms=5.5, color=color, markeredgecolor=T.SURFACE, markeredgewidth=0.8,
                    zorder=4)
        if ratio:
            ax.set_xscale("log")
            ax.axvline(1.0, color=accent, lw=0.9, ls=(0, (3, 2)), zorder=1)
            lo, hi = ax.get_xlim()
            # faixa estreita: marcas lineares (o LogLocator encheria o eixo de rotulos sobrepostos)
            narrow = [t for t in (0.8, 0.9, 1.0, 1.1, 1.2) if lo <= t <= hi]
            ax.xaxis.set_major_locator(FixedLocator(narrow) if hi / lo < 3
                                       else LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
            ax.xaxis.set_minor_formatter(plt.NullFormatter())
        else:
            ax.set_xlim(-0.03, 1.03)
            T.decimal(ax, "x", 1)
        ax.set_title(title, fontsize=7.5, color=T.INK)
        ax.grid(axis="x", color=T.RULE, lw=0.5, zorder=0)
        ax.tick_params(axis="y", length=0)
        T.despine(ax, left=True)
    axes[0].set_yticks(rows, variants)
    for lab in axes[0].get_yticklabels():
        if lab.get_text() == OURS:
            lab.set_color(accent)
            lab.set_fontweight("bold")
    fig.subplots_adjust(wspace=0.12)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


def main() -> None:
    from .data_tabular import load_tabular

    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/mlp_counterfactual")
    runs = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((out / "runs").glob("*.json"))]
    n_features = {n: load_tabular(n)[0].shape[1] for n in {r["dataset"] for r in runs}}
    plot(runs, n_features, out / "contrafactual_mlp.pdf")
    print(f"pronto: {out / 'contrafactual_mlp.pdf'}")


if __name__ == "__main__":
    main()
