"""Leituras espectrais de P3 (Subsecao `subsec:spectral`), com r = Q − 1 para todas as representacoes.

De G = V Λ Vᵀ, a energia do objeto i no modo k e Ê_ik = λ_k V_ik², e G_ii = Σ_k Ê_ik. Com os r
primeiros modos retidos (V_r):

  contencao   fracao das direcoes de classe (indicadores centrados e normalizados das classes
              preditas) contida em V_r;
  Ê_ratio     Σ_{k>r} Ê_ik / G_ii, a parte da energia de i fora de V_r, lida como preditora do erro.

r e fixado de fora (Q − 1, a dimensao das direcoes de classe), para que uma diferenca no numero de
modos retidos nao seja lida como diferenca de geometria.
"""

from __future__ import annotations

import numpy as np


def eigendecompose(gram: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Autovalores em ordem decrescente, clipados em zero, e seus autovetores."""
    vals, vecs = np.linalg.eigh(0.5 * (gram + gram.T))
    order = np.argsort(vals)[::-1]
    return np.maximum(vals[order], 0.0), vecs[:, order]


def class_directions(labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Indicadores de classe centrados e normalizados, uma coluna por classe presente."""
    present = np.unique(labels)
    y = (labels[:, None] == present[None, :]).astype(np.float64)
    y = y - y.mean(0, keepdims=True)
    return y / np.maximum(np.linalg.norm(y, axis=0, keepdims=True), 1e-12)


def auc(score: np.ndarray, positive: np.ndarray) -> float:
    """Area sob a curva ROC de `score` para `positive` (Mann-Whitney, empates pelo posto medio)."""
    from scipy.stats import rankdata
    score, positive = np.asarray(score, dtype=float), np.asarray(positive, dtype=bool)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0 or not np.isfinite(score).all():
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def spectral_readings(gram: np.ndarray, preds: np.ndarray, errors: np.ndarray | None,
                      n_classes: int) -> dict:
    """Contencao das direcoes de classe em V_r e AUC de Ê_ratio para o erro, r = Q − 1."""
    vals, vecs = eigendecompose(gram)
    r = int(max(1, min(n_classes - 1, len(vals))))
    y = class_directions(preds, n_classes)
    proj = vecs[:, :r].T @ y
    energy = vals[None, :] * vecs**2
    ratio = 1.0 - energy[:, :r].sum(1) / np.maximum(energy.sum(1), 1e-300)
    return {"containment_k": float((proj**2).sum() / max((y**2).sum(), 1e-12)),
            "e_ratio_auc_k": auc(ratio, errors) if errors is not None else float("nan")}
