"""Train a CNN on MNIST and compare its spatial representations in Fannar.

    python -m pip install -e ".[torch]" torchvision
    python examples/image_mnist_cnn.py

The first run downloads MNIST into build/mnist-data. Figures go in build/mnist-cnn.
"""

import argparse
from copy import deepcopy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402
from torchvision.datasets import MNIST  # noqa: E402
from torchvision.transforms import ToTensor  # noqa: E402

from fannar.image import ImageInterpreter  # noqa: E402


def main():
    """Train on the official training split and render Fannar figures for held-out images."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("build/mnist-data"))
    parser.add_argument("--out", type=Path, default=Path("build/mnist-cnn"))
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    train = MNIST(args.data_dir, train=True, transform=ToTensor(), download=True)
    test = MNIST(args.data_dir, train=False, download=True)
    args.out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = nn.Sequential()
    model.add_module("conv1", nn.Sequential(nn.Conv2d(1, 8, 5, padding=2), nn.ReLU()))
    model.add_module("conv2", nn.Sequential(nn.MaxPool2d(2), nn.Conv2d(8, 16, 3, padding=1), nn.ReLU()))
    model.add_module("conv3", nn.Sequential(nn.MaxPool2d(2), nn.Conv2d(16, 24, 3, padding=1), nn.ReLU()))
    model.add_module("head", nn.Sequential(nn.Flatten(), nn.Linear(24 * 7 * 7, 10)))
    model.to(device)
    initial = deepcopy(model)

    train_loader = DataLoader(train, batch_size=128, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(args.epochs):
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(model(images), labels).backward()
            optimizer.step()
        print(f"Epoch {epoch + 1}/{args.epochs} complete", flush=True)
    model.eval()

    # A balanced sample from the official test split keeps the Gram matrices small.
    rng = torch.Generator().manual_seed(0)
    rows = []
    for digit in range(10):
        matches = torch.where(test.targets == digit)[0]
        rows.append(matches[torch.randperm(len(matches), generator=rng)[:50]])
    indices = torch.cat(rows)
    images = test.data[indices, None].float().div(255)
    labels = test.targets[indices]
    test_loader = DataLoader(TensorDataset(images, labels), batch_size=128)
    interp = ImageInterpreter(model, test_loader, labels.numpy(), layers=["conv1", "conv2", "conv3"],
                              reference_model=initial, class_names=[str(digit) for digit in range(10)])

    report = interp.evaluate()
    print(f"Accuracy on the {len(labels)} sampled MNIST test images: {report.meta['accuracy']:.1%}")
    interp.plot_report(report).savefig(args.out / "report.png", dpi=150)
    interp.plot_embedding().savefig(args.out / "embedding.png", dpi=150)
    interp.plot_spectrum("conv3").savefig(args.out / "spectrum_conv3.png", dpi=150)

    digits = (1, 2, 4, 7)
    predictions = torch.as_tensor(interp.predictions)
    examples = []
    for digit in digits:
        matches = torch.where(labels == digit)[0]
        correct = matches[predictions[matches] == digit]
        examples.append(int(correct[0] if correct.numel() else matches[0]))
    fig = interp.plot_energy_maps(images[examples], "conv1", labels=[str(digit) for digit in digits])
    fig.savefig(args.out / "energy_conv1.png", dpi=150)

    # conv1 keeps the 28-by-28 grid. Each map shows energy outside the other digit's subspace.
    a, b = images[examples[0]], images[examples[-1]]
    fig = interp.plot_energy_difference(a, b, "conv1", labels=("MNIST 1", "MNIST 7"))
    difference_path = args.out / "subspace_difference_conv1.png"
    fig.savefig(difference_path, dpi=175)
    print(f"Subspace comparison saved to {difference_path.resolve()}")


if __name__ == "__main__":
    main()
