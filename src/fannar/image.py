"""Images: a PyTorch CNN or vision transformer whose probed outputs are ``(N, C, H, W)``.

>>> from fannar.image import ImageInterpreter
>>> interp = ImageInterpreter(model, loader, y_test, layers=["layer1", "layer2", "layer3"],
...                           reference_model=untrained_copy, class_names=classes)
>>> interp.evaluate()
>>> interp.plot_energy_maps(images[:4], "layer2")   # one column per image

Each probed output is average-pooled to ``grid x grid`` positions (``grid=4`` by default), so an
object carries ``C x grid**2`` values per source. The objects can be an array, a tensor or a
``DataLoader`` (the first element of every batch is used). With images as objects there are no
per-feature explanations; :meth:`energy_map` reads the positions of one image instead.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .interpreter import Interpreter, require_torch
from .pipeline import positions_pipeline
from .space import _cross_subspace_energy
from .transforms import identity


def _display_input(x):
    """Convert a grayscale or channel-first RGB input to an array suitable for Matplotlib."""
    if hasattr(x, "detach"):
        x = x.detach().cpu().float().numpy()
    image = np.asarray(x)
    if image.ndim == 2:
        return image
    if image.ndim != 3 or image.shape[0] not in (1, 3):
        return None
    if image.shape[0] == 1:
        return image[0]
    rgb = np.moveaxis(image, 0, -1)
    # Standardized model inputs may fall outside the display range for floating-point RGB.
    if rgb.dtype != np.uint8 and (rgb.min() < 0 or rgb.max() > 1):
        low, high = float(rgb.min()), float(rgb.max())
        rgb = (rgb.astype(float) - low) / (high - low if high > low else 1)
    return rgb


class ImageInterpreter(Interpreter):
    """:class:`~fannar.Interpreter` for PyTorch image classifiers.

    Parameters
    ----------
    model:
        A trained PyTorch classifier returning logits ``(N, K)``.
    X:
        Images ``(n, C, H, W)`` as an array or tensor, or a ``DataLoader``.
    y:
        True labels (integers ``0 .. K-1``).
    layers:
        Module names to probe, as in ``model.named_modules()``.
    grid:
        Positions kept per spatial axis when pooling each probed output (``None`` keeps all of them,
        which makes the sources much larger).
    class_names:
        Names of the classes, used by the plots and the error explanations.
    **kwargs:
        Passed to :class:`~fannar.Interpreter` (``reference_model``, ``pipeline``, ``baselines``, ``k``)
        and from it to :class:`~fannar.TorchSources` (``target``, ``fixed_class``, ``device``,
        ``batch_size``...).
    """

    def __init__(self, model, X, y=None, *, layers: Sequence[str] | None = None, grid: int | None = 4,
                 class_names: Sequence[str] | None = None, **kwargs) -> None:
        require_torch("fannar.image")
        kwargs.setdefault("layout", "channels")
        super().__init__(model, X, y, layers=layers, class_names=class_names, grid=grid, **kwargs)

    def plot_energy_map(self, x, layer: str, max_side: int = 32, image=None):
        """Plot the input image and both energy fields. ``image`` can override the display image."""
        return self.plot_energy_maps([x], layer, max_side=max_side, images=None if image is None else [image])

    def plot_energy_maps(self, x, layer: str, *, max_side: int = 32, images=None,
                         labels: Sequence[str] | None = None):
        """Plot one column per model input, with retained and orthogonal energy fields.

        Pass a batch ``(N, C, H, W)`` or an iterable of individual model inputs as ``x``.
        ``images`` may supply separate display images ``(H, W)`` or ``(H, W, 3)`` in
        the same order. By default, grayscale and RGB display images are taken from ``x``.
        ``labels`` optionally names the columns. Each energy field uses a ``SymLogNorm`` color
        scale shared across images, linear up to 1% of the field's maximum and logarithmic above.
        The cells use the layer's resolution capped by ``max_side``.
        """
        from .plots import _plot_energy_grid

        inputs = list(x)
        if not inputs or any(np.ndim(row) != 3 for row in inputs):
            raise ValueError("x must contain one or more images of shape (C, H, W)")
        displays = [_display_input(row) for row in inputs] if images is None else list(images)
        if len(displays) != len(inputs) or (labels is not None and len(labels) != len(inputs)):
            raise ValueError("images and labels must match the number of model inputs")
        retained, orthogonal = zip(*(self._position_energies(row, layer, max_side) for row in inputs))
        return _plot_energy_grid({"Retained": retained, "Orthogonal": orthogonal}, displays,
                                 labels=labels, title=f"Spectral energy · {layer}")

    def energy_difference(self, a, b, layer: str | None = None, *, max_side: int = 32,
                          rank: str | int = "full") -> dict:
        """Energy at each position outside the other image's spectral subspace.

        Pass two model inputs of shape ``(C, H, W)``. They may have different spatial sizes.
        ``layer`` defaults to the last probed layer. The joint Gram uses the product of linear
        source kernels with a common origin and no trace normalization. ``rank="full"`` keeps
        all numerically positive modes. Use ``"participation"`` or a positive integer to
        retain leading modes. Tied modes at the cutoff are kept together.

        The ``a_outside_b`` and ``b_outside_a`` arrays follow the respective capped spatial
        grids. ``rank_a`` and ``rank_b`` are the effective ranks of their reference subspaces.
        """
        from .sources.torch import TorchSources

        if not isinstance(self.extractor, TorchSources):
            raise TypeError("image difference energy needs a PyTorch extractor")
        if np.ndim(a) != 3 or np.ndim(b) != 3:
            raise ValueError("a and b must each have image shape (C, H, W)")
        extractor = self.extractor
        if layer is None:
            layer = next(reversed(extractor.layers), None)
        if layer not in extractor.layers:
            raise ValueError(f"unknown layer {layer!r}; choose from {list(extractor.layers)}")
        shape_a = extractor.position_shape(a, layer, max_side)
        shape_b = extractor.position_shape(b, layer, max_side)
        if len(shape_a) != 2 or len(shape_b) != 2:
            raise ValueError("the layer must produce a spatial grid for each image")

        sources_a = extractor.positions(a, layer, max_side)
        sources_b = extractor.positions(b, layer, max_side)
        sources = {name: np.concatenate((source, sources_b[name])) for name, source in sources_a.items()}
        G = positions_pipeline(list(sources), final=identity)(sources, keep_components=False).G
        result = _cross_subspace_energy(G, split=int(np.prod(shape_a)), rank=rank)
        result["a_outside_b"] = result["a_outside_b"].reshape(shape_a)
        result["b_outside_a"] = result["b_outside_a"].reshape(shape_b)
        return result

    def plot_energy_difference(self, a, b, layer: str | None = None, *, max_side: int = 32,
                               rank: str | int = "full", images=None, labels=None):
        """Show the inputs and their residual maps with a shared ``SymLogNorm`` scale.

        ``max_side`` and ``rank`` are passed to ``energy_difference``. Use ``images`` to provide
        separate display images and ``labels`` to name the two columns, both in A, B order.
        """
        from .plots import _plot_energy_difference

        displays = [_display_input(a), _display_input(b)] if images is None else list(images)
        if len(displays) != 2:
            raise ValueError("images must contain two display images in the order A, B")
        if labels is not None and len(labels) != 2:
            raise ValueError("labels must contain two display labels in the order A, B")
        difference = self.energy_difference(a, b, layer, max_side=max_side, rank=rank)
        fields = (difference["a_outside_b"], difference["b_outside_a"])
        return _plot_energy_difference(fields, displays, labels)


__all__ = ["ImageInterpreter"]
