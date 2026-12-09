"""Suite de imagens: P1, P2 (fontes isoladas), P3 e P6 com a ResNet, e P7 no CIFAR-100 e na AWA.

As mesmas leituras de `tabular_suite.py` (`src/suite.py`), com as fontes de `src/sources.py`
(estado pos-ReLU, gradiente da margem contrastiva da classe 0 e filtro efetivo ativado, reduzidos a
uma grade 4x4). Cada semente e um treino (`src/train_images.py`), e o seu estado inicial e o modelo
nao treinado do piso. Em P7, a leitura semantica vai junto da mesma leitura feita sobre a confusao
suave do modelo (`behaviour_semantic`).

Uso:
    python image_suite.py                         # as dezesseis bases da suite, 3 sementes
    python image_suite.py --datasets cifar100     # 8 sementes no Pet e no CIFAR-100
    python image_suite.py --datasets PathMNIST AWA --seeds 1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src import plots_suite as P
from src import suite as S
from src.data_images import DATASETS, SUITE, ImageDataset, load_images, make_loader, semantic_reference, tensors
from src.sampling import gram_sample
from src.sources import extract_sources
from src.train_images import load_or_train, models_from
from tabular_suite import add_reading_args

SEEDS = {"pets": 8, "cifar100": 8}  # as bases da suite: 3


@torch.no_grad()
def test_probabilities(model, data, test, blob, device, workers) -> np.ndarray:
    ds = ImageDataset(data["images"][test], data["labels"][test], blob["mean"], blob["std"])
    return np.concatenate([torch.softmax(model(x.to(device)), 1).cpu().numpy()
                           for x, _ in make_loader(ds, 256, workers=workers)])


def run_one(name: str, seed: int, args, device: torch.device) -> dict:
    blob = load_or_train(name, seed, epochs=args.epochs, workers=args.workers)
    data = load_images(name)
    model, untrained = models_from(blob, device)
    test = np.flatnonzero(data["split"] == 1)
    labels_te = data["labels"][test]
    n_classes = blob["n_classes"]
    probs = test_probabilities(model, data, test, blob, device, args.workers)
    refs = S.behaviour_references(probs, labels_te, n_classes, semantic_reference(name, data))

    sample = test[gram_sample(labels_te, n_classes, seed)]
    labels = data["labels"][sample]
    x = tensors(data, sample, blob["mean"], blob["std"])
    loader = DataLoader(TensorDataset(x, torch.from_numpy(labels)), batch_size=args.batch)
    blocks = model.block_names
    flips = S.flip_rates(model, x, device, args.sigmas, seed, args.batch)
    stability = [1.0 - flips[f"{b}@2"] for b in blocks]
    ext = extract_sources(model, loader, blocks, device, grid=args.grid, target=args.fixed_target)
    ext_u = extract_sources(untrained, loader, blocks, device, grid=args.grid, target=args.fixed_target,
                            trained=False)
    out = S.analyse(ext.sources, ext_u.sources, blocks, labels, ext.preds, refs, stability, args, device)
    result = {"dataset": name, "seed": seed, "n_classes": n_classes, "val_acc": blob["val_acc"],
              "epochs": blob["epoch"], "test_acc": float((probs.argmax(1) == labels_te).mean()),
              "n_sample": len(labels), "blocks": blocks, "flip": flips,
              "sample_errors": int((ext.preds != labels).sum()), **out}
    if "behaviour_semantic" in refs:
        result["behaviour_semantic"] = refs["behaviour_semantic"]
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(SUITE), choices=DATASETS)
    ap.add_argument("--seeds", type=int, default=None, help="padrao: 3 na suite, 8 no Pet e no CIFAR-100")
    ap.add_argument("--sigmas", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    ap.add_argument("--grid", type=int, default=4, help="pooling das fontes: grade grid x grid (P = 16)")
    ap.add_argument("--epochs", type=int, default=None, help="padrao: 60 (120 no Pet); so se o modelo ainda nao existe")
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--workers", type=int, default=2)  # cada processo reserva ~2,5 GB no Windows
    add_reading_args(ap)
    ap.add_argument("--out", default=None, help="padrao: outputs/image_suite, ou outputs/<base>_suite fora da suite")
    args = ap.parse_args()

    in_suite = all(n in SUITE for n in args.datasets)
    out = Path(args.out or ("outputs/image_suite" if in_suite else f"outputs/{'_'.join(args.datasets)}_suite"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    keys = [(n, s) for n in args.datasets for s in range(args.seeds or SEEDS.get(n, 3))]
    runs = S.run_all(keys, lambda name, seed: run_one(name, seed, args, device), out, S.describe_suite)
    S.report(runs, out, f"Espaço de representação — {', '.join(args.datasets) if not in_suite else 'suíte de imagens'}",
             P.plot_suite)
    print(f"pronto: {out}/")


if __name__ == "__main__":
    main()
