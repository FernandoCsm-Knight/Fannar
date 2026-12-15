import numpy as np
import pytest

from fannar import CounterfactualResult, Interpreter, KernelPipeline
from fannar.counterfactual import _representation_gain


def test_gain_uses_the_product_rule_even_at_zero_similarity():
    current = [np.array([1.0, 0.0])] * 2
    references = [np.array([[-1.0, 0.0], [0.0, 1.0]]),
                  np.array([[1.0, 0.0], [0.0, 1.0]])]
    candidates = [np.array([[0.0, 1.0], [1.0, 0.0]]),
                  np.array([[1.0, 0.0], [-1.0, 0.0]])]

    # In the first row of references, a zero kernel only cancels the second derivative.
    np.testing.assert_allclose(_representation_gain(current, candidates, references), [0.375, 0.0])


def test_search_moves_toward_neighbor_values_and_stops_at_first_flip():
    X = np.array([[0, 0, 0], [1, 1, 1]])

    def extract(rows):
        mask = (rows >= 0.5) @ np.array([1, 2, 4])
        angle = np.array([0, 0.6, 0.4, 0.1, 0.2, 1.0, 0.3, np.pi / 2])[mask]
        return {"state": {"encoding": np.column_stack((np.cos(angle), np.sin(angle)))}}, (mask & 5) == 5

    interp = Interpreter(None, X, extractor=extract, pipeline=KernelPipeline(["encoding"]))
    result = interp.counterfactual(0, target=1, k=5)

    assert isinstance(result, CounterfactualResult)
    assert result.valid and result.changed == (0, 2)
    np.testing.assert_array_equal(result.neighbors, [1])
    np.testing.assert_array_equal(result.candidate, [0.5, 0, 0.5])
    np.testing.assert_array_equal(result.original, X[0])
    np.testing.assert_array_equal(X, [[0, 0, 0], [1, 1, 1]])

    frozen = interp.counterfactual(0, target=1, mutable=[0, 1])
    # Moving feature 1 never raises the similarity to the target, so it stays blocked.
    assert not frozen.valid and frozen.changed == (0,)
    np.testing.assert_array_equal(frozen.candidate, [0.5, 0, 0])
    assert not interp.counterfactual(0, target=1, mutable=[]).valid
    assert not interp.counterfactual(0, target=2).valid
    assert interp.counterfactual(0, target=0).valid
    with pytest.raises(ValueError, match="feature indices"):
        interp.counterfactual(0, target=1, mutable=[3])


def test_search_selects_neighbors_in_the_representation_and_copies_their_values():
    X = np.array([[0, 5], [1, 3], [4, 2], [6, 1]])

    def extract(rows):
        first = rows[:, 0]
        angles = np.interp(first, [0, 1, 4, 6], [0, np.pi, 0.1, 0.2])
        return {"state": {"encoding": np.column_stack((np.cos(angles), np.sin(angles)))}}, first >= 1

    interp = Interpreter(None, X, extractor=extract, pipeline=KernelPipeline(["encoding"])).fit()
    result = interp.counterfactual(0, target=1, k=2, mutable=[0])

    np.testing.assert_array_equal(result.neighbors, [2, 3])
    assert result.valid and result.changed == (0,)
    np.testing.assert_array_equal(result.candidate, [1, 5])


def test_tree_uses_class_indices_and_preserves_immutable_features():
    from fannar.tree import TreeInterpreter

    tree_class = pytest.importorskip("sklearn.tree").DecisionTreeClassifier
    train = [[2, 0], [4, 0], [5, 0], [8, 0]]
    tree = tree_class(max_depth=1, random_state=0).fit(train, ["low", "low", "high", "high"])
    X = np.array([[2, 10], [6, 20], [8, 30], [10, 40]])
    result = TreeInterpreter(tree, X).counterfactual(0, target=0, k=2, mutable=[0])

    assert result.valid and tree.predict(result.candidate[None]).item() == "high"
    np.testing.assert_array_equal(result.candidate, [5, 10])


def test_tabular_pytorch_counterfactual_follows_the_field():
    torch = pytest.importorskip("torch")
    from fannar.tabular import TabularInterpreter

    model = torch.nn.Sequential(torch.nn.Linear(2, 2)).double()
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor([[-1.0, 0.0], [1.0, 0.0]]))
        model[0].bias.copy_(torch.tensor([0.0, 1.0]))
    X = torch.tensor([[-2.0, 2.0], [3.0, 4.0]], dtype=torch.float64)
    interp = TabularInterpreter(model, X, layers=["0"], dtype=torch.float64,
                                pipeline=KernelPipeline(["activations"]))
    result = interp.counterfactual(0, target=1, mutable=[0])

    # The field raises feature 0; the first fraction toward 3 that flips the model is 1/2.
    assert result.valid and result.changed == (0,)
    np.testing.assert_array_equal(result.candidate, [0.5, 2])
    with torch.no_grad():
        assert model(torch.from_numpy(result.candidate[None])).argmax(1).item() == 1


def test_similarity_field_matches_finite_differences():
    torch = pytest.importorskip("torch")
    from fannar.counterfactual import _class_similarity, _unit_rows
    from fannar.sources.torch import TorchSources

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Tanh(), torch.nn.Linear(4, 3)).double()
    sources = TorchSources(model, ["1"], dtype=torch.float64)
    names = ["parameters", "activations", "gradients"]
    refs = sources(torch.randn(5, 3, dtype=torch.float64)).layers["1"]
    references = [_unit_rows(refs[name]) for name in names]
    x = np.array([0.3, -0.2, 0.5])

    def similarity(rows):
        layer = sources(rows).layers["1"]
        return _class_similarity([_unit_rows(layer[name]) for name in names], references)

    eps = 1e-6
    numeric = (similarity(x + eps * np.eye(3)) - similarity(x - eps * np.eye(3))) / (2 * eps)
    np.testing.assert_allclose(sources.similarity_field(x, "1", names, references), numeric, rtol=1e-5, atol=1e-9)
