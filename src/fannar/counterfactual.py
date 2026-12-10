"""Sequential counterfactual search in the paper's representation geometry."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kernels import as_matrix


@dataclass
class CounterfactualResult:
    """One search result, including the last attempted row when the search fails.

    ``neighbors`` indexes the rows used for the input-space mean. ``changed`` holds feature
    indices in the order the search moved them. ``prediction`` is the model prediction of
    ``candidate``. Use ``valid`` to check whether the candidate reached ``target``.
    """

    target: int | str
    original: np.ndarray
    candidate: np.ndarray
    prediction: int | str
    neighbors: np.ndarray
    changed: tuple[int, ...]

    @property
    def valid(self) -> bool:
        """Whether the candidate was predicted as the requested target class."""
        return bool(self.prediction == self.target)


def _unit_rows(values):
    """Flatten each object's source and normalize its nonzero rows to unit length."""
    rows = as_matrix(values)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    return rows / np.where(norms > 0, norms, 1.0)


def _components(current, references):
    """Evaluate the shifted cosine kernel against the target references, one array per source."""
    return [(1 + ref @ row) / 2 for row, ref in zip(current, references)]


def _representation_gain(current, candidates, references):
    """Estimate each candidate's gain in mean target similarity by the product rule.

    Each source contributes the dot product of its representation change with the derivative
    of the mean joint kernel with respect to that source.
    """
    components = _components(current, references)
    gains = np.zeros(len(candidates[0]))
    # Prefix and suffix products keep the derivative defined when a component is zero.
    prefix = [np.ones(len(references[0]))]
    for component in components:
        prefix.append(prefix[-1] * component)
    suffix = np.ones_like(prefix[0])
    for l in reversed(range(len(components))):
        grad = ((prefix[l] * suffix) @ references[l]) / (2 * len(suffix))
        gains += (candidates[l] - current[l]) @ grad
        suffix *= components[l]
    return gains


def _search_counterfactual(extractor, sources, names, X, i, target, layer, k, mutable):
    """Move mutable features toward the target neighbors' mean until the model flips or moves run out."""
    original = X[i].copy()
    x = original.copy()
    predictions = np.asarray(sources.predictions)
    prediction = predictions[i]
    pool = np.flatnonzero(predictions == target)
    if prediction == target or len(pool) == 0:
        return CounterfactualResult(target, original, x, prediction, np.empty(0, dtype=int), ())

    if layer is None:
        if not sources.layer_names:
            raise ValueError("counterfactual needs a layer with representation sources")
        layer = sources.layer_names[-1]
    available = sources.layers[layer]
    rows = np.r_[i, pool]
    normalized = [_unit_rows(as_matrix(available[name])[rows]) for name in names]
    references = [source[1:] for source in normalized]
    current = [source[0] for source in normalized]

    # Evaluate the query row of the joint Gram. Centering and trace scaling preserve its distance order.
    cross = np.prod(_components(current, references), axis=0)
    diagonal = np.prod([(1 + np.einsum("ij,ij->i", ref, ref)) / 2 for ref in references], axis=0)
    nearest = pool[np.argsort(diagonal - 2 * cross, kind="stable")[:k]]
    mean = X[nearest].mean(axis=0)
    remaining = np.flatnonzero(mutable & (mean != original))
    changed = []
    fractions = np.array([0.25, 0.5, 0.75, 1.0])

    while remaining.size:
        # Compare the current point with one full move per remaining feature.
        batch = np.repeat(x[None, :], len(remaining) + 1, axis=0)
        batch[np.arange(1, len(batch)), remaining] = mean[remaining]
        extracted = extractor(batch).layers[layer]
        normalized = [_unit_rows(extracted[name]) for name in names]
        gains = _representation_gain([u[0] for u in normalized], [u[1:] for u in normalized], references)
        best = int(np.argmax(gains))
        feature = remaining[best]
        remaining = np.delete(remaining, best)
        changed.append(int(feature))

        trials = np.repeat(x[None, :], len(fractions), axis=0)
        trials[:, feature] = (1 - fractions) * x[feature] + fractions * mean[feature]
        trial_predictions = np.asarray(extractor(trials).predictions)
        hits = np.flatnonzero(trial_predictions == target)
        if len(hits):
            hit = hits[0]
            return CounterfactualResult(target, original, trials[hit].copy(), trial_predictions[hit],
                                        nearest, tuple(changed))
        x = trials[-1].copy()
        prediction = trial_predictions[-1]

    return CounterfactualResult(target, original, x, prediction, nearest, tuple(changed))
