"""Counterfactual search guided by the field of similarity to the target class (the paper's algorithm)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kernels import as_matrix

FRACTIONS = np.array([0.25, 0.5, 0.75, 1.0])


@dataclass
class CounterfactualResult:
    """One search result, including the last accepted row when the search fails.

    ``neighbors`` indexes the target-class rows whose values the search may copy. ``changed``
    holds feature indices in the order the search first moved them. ``prediction`` is the model
    prediction of ``candidate``. Use ``valid`` to check whether the candidate reached ``target``.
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


def _class_similarity(rows, references):
    """Mean joint kernel of each row (one matrix per source) to the target references."""
    joint = np.ones((len(rows[0]), len(references[0])))
    for row, ref in zip(rows, references):
        joint *= (1 + row @ ref.T) / 2
    return joint.mean(axis=1)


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


def _field_function(extractor, layer, names, references):
    """``x -> grad_x k̄_c(x)`` when the extractor can differentiate its sources, else ``None``."""
    field = getattr(extractor, "similarity_field", None)
    if field is None:
        return None
    return lambda x: field(x, layer, names, references)


def _search_counterfactual(extractor, sources, names, X, i, target, layer, k, mutable):
    """Move one feature at a time toward the values of the nearest target-class rows."""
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
    values = X[nearest].astype(float)
    field = _field_function(extractor, layer, names, references)
    score = float(_class_similarity([u[None] for u in current], references)[0])
    blocked: set[int] = set()
    changed: list[int] = []

    for _ in range(2 * X.shape[1]):
        delta = values - x[None, :]
        moves = (np.abs(delta) > 0) & mutable[None, :]
        if blocked:
            moves[:, sorted(blocked)] = False
        if field is None:
            # No derivative in the input: score a full move to each neighbor value in the representation.
            q, f = np.nonzero(moves)
            if not len(f):
                break
            batch = np.repeat(x[None, :], len(f) + 1, axis=0)
            batch[np.arange(1, len(batch)), f] = values[q, f]
            extracted = extractor(batch).layers[layer]
            units = [_unit_rows(extracted[name]) for name in names]
            feature = int(f[int(np.argmax(_representation_gain([u[0] for u in units], [u[1:] for u in units],
                                                                references)))])
        else:
            v = np.asarray(field(x), dtype=float)
            moves &= np.sign(delta) == np.sign(v)[None, :]
            features = np.flatnonzero(moves.any(axis=0))
            if not len(features):
                break
            feature = int(features[int(np.argmax(np.abs(v[features])))])

        targets = values[moves[:, feature], feature]
        steps = np.unique((x[feature] + FRACTIONS[None, :] * (targets[:, None] - x[feature])).ravel())
        steps = steps[np.argsort(np.abs(steps - x[feature]), kind="stable")]
        trials = np.repeat(x[None, :], len(steps), axis=0)
        trials[:, feature] = steps
        extracted = extractor(trials)
        trial_predictions = np.asarray(extracted.predictions)
        hits = np.flatnonzero(trial_predictions == target)
        if len(hits):
            hit = hits[0]
            return CounterfactualResult(target, original, trials[hit].copy(), trial_predictions[hit],
                                        nearest, tuple(changed + [feature] * (feature not in changed)))
        # No flip: keep the candidate closest to the target class, if it gets closer at all.
        units = [_unit_rows(extracted.layers[layer][name]) for name in names]
        similarity = _class_similarity(units, references)
        best = int(np.argmax(similarity))
        if similarity[best] <= score:
            blocked.add(feature)
            continue
        x, score, prediction = trials[best].copy(), float(similarity[best]), trial_predictions[best]
        if feature not in changed:
            changed.append(feature)

    return CounterfactualResult(target, original, x, prediction, nearest, tuple(changed))
