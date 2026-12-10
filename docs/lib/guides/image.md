# Images

`fannar.image` interprets PyTorch image classifiers (CNNs, residual networks, vision transformers
whose blocks return `(N, C, H, W)`). `ImageInterpreter` is an
[`Interpreter`](../reference/interpreter.md) with defaults for images.

```python
from fannar.image import ImageInterpreter

interp = ImageInterpreter(
    model, test_loader, y_test,               # array, tensor or DataLoader
    layers=["layer1", "layer2", "layer3"],
    reference_model=initial,
    class_names=classes,
)
report = interp.evaluate()
interp.plot_embedding()
```

`X` can be an array, a tensor or a `DataLoader` (the first element of each batch is used, so
`(image, label)` batches work as they are).

## Pooling

A convolutional output `(N, C, H, W)` is average-pooled to `grid × grid` positions, so each object
has `C × grid²` values per source. `ImageInterpreter` uses `grid=4`. A larger grid keeps more
spatial detail, but the size of the sources (and the [cost](cost.md)) grows with `grid²`.
`grid=None` keeps every position.

## Energy fields across images

With images as objects there are no per-feature explanations (`explain_pair` needs vector
inputs). To see which parts of one image carry the model's energy, use the positions of that
image as the objects.

```python
retained = interp.energy_map(image, "layer2")
orthogonal = interp.energy_map(image, "layer2", kind="orthogonal")
interp.plot_energy_map(image, "layer2", image=rgb)  # one column with the input and both fields
interp.plot_energy_maps(X[:4], "layer2", labels=["A", "B", "C", "D"])
```

Each image gets its own Gram over spatial positions and its own participation rank. Retained
energy sums the modes up to that rank. Orthogonal energy sums the remaining modes. Each energy
row uses a shared `SymLogNorm` color scale across its images. The scale is linear from zero to
1% of that row's maximum and base-10 logarithmic above it. The original image is shown separately
and in grayscale behind each field. Pass `images=` to the batch method for separate display
images when model inputs are standardized or otherwise preprocessed.

`max_side` (default 32) caps the grid because the Gram matrix is `P × P`. The plot shows the
native cells of this grid without smoothing. A lower-resolution layer therefore shows one
energy value per spatial cell, displayed over the corresponding region of the input.

## Energy of the difference between images

Pass two aligned images of the same shape in the model's input scale.

```python
diff = interp.energy_difference(image_a, image_b, "conv2")
diff["E_total"], diff["E_par"], diff["E_perp"]  # one value per position
interp.plot_energy_difference(image_a, image_b, "conv2")
```

At each position $s$, the difference is $\delta_s=\phi_A(s)-\phi_B(s)$, with $\phi$ given by the
product of linear source kernels. The Gram of these differences is
$G_\delta=K_{AA}+K_{BB}-K_{AB}-K_{BA}$. Its diagonal is the total energy at each position. The
retained and orthogonal maps come from the spectral decomposition of this same difference Gram.
The method skips centering and trace normalization to preserve the magnitude of the difference.
Swapping the two inputs gives the same energy. For a meaningful position-by-position comparison,
use images that share a spatial frame of reference.

The plot shows both originals and the total energy in `SymLogNorm` by default. Use
`kind="retained"` or `kind="orthogonal"` to show either part of the energy.

## Full example

[`examples/image_digits_cnn.py`](https://github.com/FernandoCsm-Knight/Fannar/blob/main/examples/image_digits_cnn.py)
trains a three-block CNN on the 8×8 `digits` and draws both energy fields for four images. See
[Examples](../examples.md#images-and-where-the-energy-sits).

## Things to watch

- **Name the blocks.** The layers are module names. With `nn.Sequential` and anonymous children
  they are `"0"`, `"1"`… Name the blocks (`add_module("conv1", ...)`) or look them up in
  `dict(model.named_modules())`.
- **Probe the block, not a lone ReLU.** Probing a block's output gives the state the next block
  reads. The parameter source is found inside the block (the last convolution with as many
  output channels). If it is not, pass `weight_modules={"layer": "path.to.conv"}`.
- **Batch norm and dropout.** The extraction puts the model in `eval()` mode and restores it
  afterwards, so batch statistics are not updated.
- **Memory.** The sources hold `n × C × grid²` values per layer and source. For wide layers,
  lower `grid` or the number of objects before raising anything else.
