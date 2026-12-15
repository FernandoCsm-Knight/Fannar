# Explanations

Beyond the readings on whole spaces, Fannar explains individual decisions **by contrast**: why
does the model place object $i$ apart from object $j$? Pair explanations need vector inputs,
`X` of shape `(n, F)`.

## Pairs

For a pair $(a, b)$ and a feature $f$, let $a^{(f \leftarrow b)}$ be $a$ with feature $f$ replaced by
its value in $b$. In a layer's representation space, with $K$ the joint kernel of the sources
($K(a, a) = 1$),

$$
w(a, b; f) = K\big(a^{(f \leftarrow b)}, b\big) - K\big(a^{(f \leftarrow b)}, a\big) - K(a, b) + 1,
$$

and the score of $f$ reads the swap in both directions,

$$
w_f = \tfrac{1}{2}\big[\, w(x_i, x_j; f) + w(x_j, x_i; f) \,\big].
$$

A high $w_f$ means the swap brings each object towards the other: the feature is part of what
separates them for the model. Only the $2F + 2$ rows $x_j, x_i$, $x_i^{(f \leftarrow j)}$ and
$x_j^{(f \leftarrow i)}$ go through the model, so the cost is linear in the number of features.
The library computes $w$ from the distances of the pipeline's space,
$w(a, b; f) = \tfrac{1}{2}[d^2(a, b) - d^2(a^{(f \leftarrow b)}, b) + d^2(a^{(f \leftarrow b)}, a)]$,
which equals the expression above up to the scale of the final transform.

```python
expl = interp.explain_pair(i)          # j = nearest object (in input space) with another prediction
expl = interp.explain_pair(i, j)       # or an explicit partner
expl.j, expl.pred_i, expl.pred_j

expl.top(5)                            # [(feature, x_i, x_j, share), ...], last layer
expl.top(5, layer="layer2")
expl.ranking(), expl.shares()          # indices, and positive scores normalised to sum 1
expl.scores["layer2"]                  # raw w_f per feature
expl.to_frame()                        # pandas
expl.plot(k=8)                         # share per layer (heatmap) and the values of i and j
```

!!! warning "First order"
    $w_f$ swaps one feature at a time. Features that only matter together with others get
    no credit.

## Errors

`explain_errors` aggregates pair explanations over the model's mistakes. Each misclassified
object $i$ is paired with the nearest object the model gets right **in the true class of $i$**,
so the shares say which features keep the error away from where it belongs.

```python
errs = interp.explain_errors()                 # against="correct" (default) or "unlike"
errs = interp.explain_errors(max_errors=200, reference=100, seed=0)

errs.top(5)                    # [(feature, mean share, fraction of errors where it is first)]
errs.mean_shares()             # per feature, over the errors
errs.reference_shares()        # the same over correctly predicted objects: the general importance
errs.direction()               # +1: errors have lower values than their partners; −1: higher
errs.confusions()              # [(true, predicted, count)], most frequent first
errs.by_class(), errs.by_confusion()
errs.pairs                     # [(error, partner)], e.g. for swap_test
errs.to_frame()
errs.plot(rows="class")        # or rows="confusion"
```

Compare `mean_shares()` with `reference_shares()`: a feature with a high share among the errors
but a low one in general is specific to the mistakes.

## Validating with the swap test

The pair ranking is validated outside the geometry. Copy the top-$k$ features of $j$ into $i$,
for $k = 0, \dots, F$, and check whether the model's prediction becomes the prediction of $j$; the
area under that curve is higher when the ranking finds the decisive features sooner. This is the
procedure of nearest-instance counterfactuals such as NICE.

```python
interp.swap_test(50, layer="layer3")
# {"method": <area>, "absdiff": <area>, "random": <area>, "pairs": 50, "layer": "layer3"}

interp.swap_test(errs.pairs[:30])     # explicit pairs
```

`method` ranks by $w_f$, `absdiff` by $|x_j - x_i|$, and `random` shuffles the features that
differ. The method's ranking is useful where it beats both. With an integer, the pairs are random
correctly predicted objects, each with its nearest object of another prediction.

## Generating a counterfactual

`counterfactual()` applies the paper's algorithm to a numeric row in the interpreter's `X`. Pass
a target class in the same encoding as `interp.predictions`. For `TreeInterpreter`, that is an
index into `tree.classes_`. The base `Interpreter` uses the labels returned by the extractor. The
search uses model predictions and can run without true labels or a prior `fit()`.

1. Find the `k` nearest rows that the model predicts as the target class. Distance comes from
   the product of the shifted cosine kernels $(1 + \langle u_l(x), u_l(z) \rangle)/2$ over the
   selected layer's normalized sources. Their values are the only ones the search may copy.
2. Pick one mutable feature. The objective is $\bar k_c(x)$, the mean joint kernel of $x$ to
   **all** target-class rows in `X`.
   - For a PyTorch model, the pick follows the field $\nabla_x \bar k_c$, computed by automatic
     differentiation. The search takes the feature with the largest $|\partial \bar k_c/\partial x_f|$
     among those with a neighbor value in the direction of the field.
   - For other models, such as trees, it scores a full move to each neighbor value by the
     first-order change of $\bar k_c$ in the representation and takes the best one.
3. Try 25%, 50%, 75%, and 100% of the way to each neighbor value of that feature, nearest first.
   Return the first candidate the model predicts as the target. Otherwise keep the candidate
   with the largest $\bar k_c$ if it raises $\bar k_c$, or block the feature if none does. Stop
   after $2F$ steps.

`layer` defaults to the last extracted layer. `k` defaults to the interpreter's `k` (initially 5)
and is capped at the number of target rows. The pipeline selects source names. The search uses
the paper's kernel and distance for those sources, including when the interpreter uses custom
kernels or transforms for its other readings.

```python
# `tree` and `X` from the runnable counterfactual example
from fannar.tree import TreeInterpreter

interp = TreeInterpreter(tree, X)
target = tree.classes_.tolist().index("high")
result = interp.counterfactual(0, target=target, k=2, mutable=[0])

if result.valid:
    print(tree.predict(result.candidate[None])[0], result.candidate.tolist())
    # high [5.0, 10.0]
```

`result.neighbors` indexes the rows whose values the search may copy, and `result.changed` lists
the feature indices in the order they were first moved. If the search runs out of moves or the
target class has no reference rows, `result.valid` is `False` and `result.candidate` is the last
kept row, or a copy of the original if no move was kept. If the original already has the target
prediction, the result is valid with zero changes.

Use `mutable` to specify the indices of continuous features the search may change. Include only
columns for which interpolation toward a neighbor's value produces meaningful inputs. The search
is greedy and may run out of moves without reaching an attainable target. See the
[runnable example](../examples.md#counterfactual-with-a-tree) and the
[API reference](../reference/explanations.md#fannar.CounterfactualResult).

## Energy maps

For a single input with spatial structure (an image, a series, a sequence of tokens), the
**positions** of that input can be the objects. `energy_map` builds the space of the positions of
one layer and returns the retained energy $E_\parallel$ of each one:

```python
emap = interp.energy_map(x, "layer2", max_side=32)   # (h, w) for images, (L,) for sequences
outside = interp.energy_map(x, "layer2", kind="orthogonal")
interp.plot_energy_map(x, "layer2", image=rgb)       # plots both fields for one image
```

The components use linear kernels without the angular transform, which would give every
position the same energy (`fa.positions_pipeline()`). `max_side` caps the grid, since the Gram
is $P \times P$ for $P$ positions. Energy maps need a PyTorch model. For a comparison across
images, see [Energy fields across images](image.md#energy-fields-across-images).
