"""Figura das leituras do espaco de representacao por bloco (ver `src/theme.py`).

Cada painel e uma leitura ao longo dos blocos: uma linha fina por base (media entre sementes), a
media entre bases em destaque com a faixa de ± um desvio padrao, as fontes isoladas e o piso
cruzado tracejado. Com uma base so, a faixa e entre sementes.
"""

from __future__ import annotations

import numpy as np

from . import theme as T

T.use()

import matplotlib.pyplot as plt  # noqa: E402,F401  (tema antes do pyplot)

PANELS = [
    ("knn_pred", "k-vizinhos contra a predição"),
    ("correctness_auc", "AUC da margem kNN para o acerto"),
    ("confusion_soft", "Spearman com a confusão suave"),
    ("containment_k", r"contenção das classes em $V_r$ ($r = Q-1$)"),
    ("e_ratio_auc_k", r"AUC de $\hat E_{\mathrm{ratio}}$ para o erro ($r = Q-1$)"),
    ("semantic", "organização semântica (P7)"),
]


def _curve(summary, key):
    if len(summary["datasets"]) == 1:
        m, s = summary["per_dataset"][summary["datasets"][0]][key]
    else:
        m, s = summary["across"][key]
    return np.asarray(m, dtype=float), np.asarray(s, dtype=float)


def plot_suite(summary: dict, path: str) -> None:
    blocks, names = summary["blocks"], summary["datasets"]
    panels = [(k, t) for k, t in PANELS if np.isfinite(_curve(summary, f"{k}/joint")[0]).any()]
    x = np.arange(len(blocks))
    cols = 3
    rows = int(np.ceil(len(panels) / cols))
    fig, axes = T.grid(rows, cols, width="page", height=2.3 * rows)
    axes = np.atleast_1d(axes).ravel()
    for ax, (key, title) in zip(axes, panels):
        if len(names) > 1:
            for n in names:
                ax.plot(x, np.asarray(summary["per_dataset"][n][f"{key}/joint"][0], dtype=float),
                        color=T.COLOR["joint"], lw=0.5, alpha=0.3)
        m, s = _curve(summary, f"{key}/joint")
        ax.fill_between(x, m - s, m + s, color=T.COLOR["joint"], alpha=0.18, linewidth=0)
        ax.plot(x, m, lw=1.6, ms=3.4, **T.series("joint"))
        for source in ("activations", "grads", "params"):
            ax.plot(x, _curve(summary, f"{key}/{source}")[0], lw=1.0, ms=3.0, **T.series(source))
        ax.plot(x, _curve(summary, f"{key}/floor")[0], lw=1.0, ms=3.0, **T.control("piso cruzado"))
        ax.set_title(title, fontsize=8.0)
        ax.set_xticks(x)
        ax.set_xticklabels(blocks)
        ax.set_xlim(-0.35, len(blocks) - 0.65)
        T.despine(ax)
        T.decimal(ax, "y", 1)
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=5, fontsize=7.0,
               bbox_to_anchor=(0.5, -0.03))
    T.panel_tags([a for a in axes if a.get_visible()])
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    T.save(fig, path)
