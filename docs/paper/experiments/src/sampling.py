"""Amostra de teste das matrizes de Gram (Subsecao `subsec:dados`).

n = max(500, 10Q) objetos tirados do teste, com ate n/Q por classe. As classes com menos objetos
no teste entram inteiras, e as vagas que sobram sao distribuidas entre as demais, uma a uma e em
ordem aleatoria, ate somar n (ou acabar o teste).
"""

from __future__ import annotations

import numpy as np


def gram_size(n_classes: int, minimum: int = 500, per_class: int = 10) -> int:
    return max(minimum, per_class * n_classes)


def gram_sample(y: np.ndarray, n_classes: int, seed: int, total: int | None = None) -> np.ndarray:
    """Posicoes (ordenadas) de `y` que formam a amostra da Gram."""
    total = total or gram_size(n_classes)
    rng = np.random.default_rng(seed)
    members = {c: rng.permutation(np.flatnonzero(y == c)) for c in range(n_classes)}
    counts = np.array([len(members[c]) for c in range(n_classes)])
    total = min(total, int(counts.sum()))
    take = np.minimum(counts, total // n_classes)
    while take.sum() < total:
        open_ = np.flatnonzero(take < counts)
        for c in rng.permutation(open_)[: total - take.sum()]:
            take[c] += 1
    return np.sort(np.concatenate([members[c][: take[c]] for c in range(n_classes)]))
