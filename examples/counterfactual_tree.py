"""Find an input that changes a fitted tree's prediction, using synthetic data."""

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from fannar.tree import TreeInterpreter


def main():
    """Verify that the counterfactual flips the tree's prediction with the second feature frozen."""
    training = np.array([[2, 0], [4, 0], [5, 0], [8, 0]])
    tree = DecisionTreeClassifier(max_depth=1, random_state=0).fit(
        training, ["low", "low", "high", "high"]
    )
    X = np.array([[2, 10], [6, 20], [8, 30], [10, 40]])
    interp = TreeInterpreter(tree, X)
    target = tree.classes_.tolist().index("high")
    result = interp.counterfactual(0, target=target, k=2, mutable=[0])

    before, after = tree.predict(np.vstack([result.original, result.candidate]))
    assert result.valid and after == "high" and result.changed == (0,)
    print(f"{before}: {result.original.tolist()}")
    print(f"{after}: {result.candidate.tolist()}")
    print(f"Changed feature indices: {list(result.changed)}")


if __name__ == "__main__":
    main()
