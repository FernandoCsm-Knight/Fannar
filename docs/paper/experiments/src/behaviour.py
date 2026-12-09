"""Leituras que ligam a geometria da Gram ao comportamento da rede.

A afirmacao em teste nao e "a geometria separa as classes" e sim "a geometria reflete o que
*este* modelo faz"; por isso a referencia e sempre algo que a rede produziu:

  knn_loo(d, preds)      a geometria recupera a predicao
  correctness_auc        a margem por k-vizinhos antecipa onde a rede erra
  class_distance_matrix  a geometria no nivel de classe (confusao suave, P7)
"""

from __future__ import annotations

import numpy as np

from .spectral import auc


def knn_loo(d: np.ndarray, target: np.ndarray, k: int = 5) -> float:
    """Acuracia kNN leave-one-out lida direto da matriz de distancia.

    Invariante a escala da distancia, ao contrario das medias, e por isso
    comparavel entre camadas e entre representacoes.
    """
    n = len(d)
    dd = d.copy()
    np.fill_diagonal(dd, np.inf)
    order = np.argsort(dd, axis=1)[:, :k]
    votes = target[order]
    hits = 0
    for i in range(n):
        vals, counts = np.unique(votes[i], return_counts=True)
        hits += int(vals[np.argmax(counts)] == target[i])
    return hits / n


def knn_margin(d: np.ndarray, preds: np.ndarray, n_classes: int, k: int = 5) -> np.ndarray:
    """Margem por k-vizinhos de cada objeto, em [-1, 1], lida direto da matriz de distancia.

    Para cada classe predita c, a distancia media de i aos seus k vizinhos mais proximos que receberam
    a predicao c (sem o proprio i). propria = a da classe predita de i; vizinha = a menor entre as
    demais classes preditas; γ_k = (vizinha − propria) / (vizinha + propria). Invariante a escala de d,
    positiva quando i esta, localmente, dentro da regiao da propria predicao. Um objeto sem vizinhos na
    propria classe predita, ou sem outra classe predita na amostra, fica com γ_k = 0 (na fronteira).
    """
    n = len(d)
    dd = np.asarray(d, dtype=float).copy()
    np.fill_diagonal(dd, np.inf)
    near = np.full((n, n_classes), np.inf)
    for c in range(n_classes):
        mask = preds == c
        if not mask.any():
            continue
        closest = np.sort(dd[:, mask], axis=1)[:, :k]
        finite = np.isfinite(closest)
        count = finite.sum(1)
        total = np.where(finite, closest, 0.0).sum(1)
        near[:, c] = np.where(count > 0, total / np.maximum(count, 1), np.inf)
    rows = np.arange(n)
    own = near[rows, preds]
    other = near.copy()
    other[rows, preds] = np.inf
    other = other.min(1)
    ok = np.isfinite(own) & np.isfinite(other)
    return np.where(ok, (other - own) / np.maximum(other + own, 1e-12), 0.0)


def correctness_auc(d: np.ndarray, labels: np.ndarray, preds: np.ndarray, n_classes: int = 10,
                    k: int = 5) -> float:
    """AUC da margem por k-vizinhos (contra a predicao) prevendo o acerto da rede; 0,5 e o acaso.

    A margem agrupa os objetos pela classe que o modelo **prediz**. O rotulo verdadeiro entra so como a
    resposta a prever (o acerto): usa-lo tambem na margem tornaria a leitura circular, porque estar
    perto da propria classe verdadeira ja e quase o mesmo que ser classificado nela, e o sinal nao
    existiria em uso. Empates pelo posto medio.
    """
    return auc(knn_margin(d, preds, n_classes, k), preds == labels)


def class_distance_matrix(d: np.ndarray, labels: np.ndarray, n_classes: int = 10) -> np.ndarray:
    """(K, K) distancia media entre as classes, a geometria no nivel de classe."""
    out = np.zeros((n_classes, n_classes))
    for a in range(n_classes):
        ia = labels == a
        for b in range(n_classes):
            ib = labels == b
            if not ia.any() or not ib.any():
                out[a, b] = np.nan
                continue
            block = d[np.ix_(ia, ib)]
            if a == b:
                m = ~np.eye(block.shape[0], dtype=bool)
                out[a, b] = block[m].mean() if m.any() else 0.0
            else:
                out[a, b] = block.mean()
    return out
