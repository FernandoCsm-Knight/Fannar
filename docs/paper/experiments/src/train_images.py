"""Treina a ResNet numa base de imagens, uma semente por chamada (Tabela `tab:hiperparametros`).

Receita unica, sem ajuste por base alem do numero de classes: SGD com momento de Nesterov 0,9,
one-cycle com taxa maxima 0,05, decaimento de pesos 5e-4, entropia cruzada com suavizacao 0,05,
lote 64, recorte aleatorio e espelhamento horizontal (sem mistura de amostras), 60 epocas (120 no
Pet) e os pesos da epoca de maior acuracia de validacao. Treino do zero.

O checkpoint guarda tambem o estado inicial (o modelo nao treinado do piso cruzado, com os mesmos
pesos iniciais), a particao de treino e validacao e as estatisticas de normalizacao. Uma interrupcao
retoma da ultima epoca concluida.

    python -m src.train_images --dataset PathMNIST --seed 0
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import torch
import torch.nn as nn

from .data_images import DATASETS, EPOCHS, ImageDataset, channel_stats, load_images, make_loader, train_val
from .model import make_resnet

RECIPE = {"batch": 64, "momentum": 0.9, "max_lr": 0.05, "weight_decay": 5e-4, "label_smoothing": 0.05}


def evaluate(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            correct += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
            total += len(y)
    return correct / total


def train_seed(dataset: str, seed: int, out: Path, epochs: int | None = None, workers: int = 4,
               device: torch.device | None = None) -> dict:
    """Treina uma semente e grava o checkpoint; devolve o blob."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    epochs = epochs or EPOCHS.get(dataset, 60)
    data = load_images(dataset)
    size = int(data["images"].shape[1])
    train_idx, val_idx = train_val(data, seed)
    mean, std = channel_stats(data["images"][train_idx])
    n_classes = len(data["classes"])

    torch.manual_seed(seed)
    model = make_resnet(n_classes, size).to(device)
    initial = copy.deepcopy(model.state_dict())
    train_dl = make_loader(ImageDataset(data["images"][train_idx], data["labels"][train_idx], mean, std, True),
                           RECIPE["batch"], shuffle=True, drop_last=True, workers=workers)
    val_dl = make_loader(ImageDataset(data["images"][val_idx], data["labels"][val_idx], mean, std), 256,
                         workers=workers)
    opt = torch.optim.SGD(model.parameters(), lr=RECIPE["max_lr"] / 25, momentum=RECIPE["momentum"],
                          weight_decay=RECIPE["weight_decay"], nesterov=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=RECIPE["max_lr"], epochs=epochs,
                                                steps_per_epoch=len(train_dl))
    crit = nn.CrossEntropyLoss(label_smoothing=RECIPE["label_smoothing"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best, best_state, best_epoch, start = -1.0, None, 0, 1
    partial = out.with_suffix(".partial.pt")
    if partial.exists():
        state = torch.load(partial, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        initial, best, best_state, best_epoch = state["initial"], state["best"], state["best_state"], state["best_epoch"]
        start = state["epoch"] + 1
        torch.set_rng_state(state["rng"])
        print(f"{dataset} semente {seed}: retomando da época {start}", flush=True)
    for epoch in range(start, epochs + 1):
        model.train()
        t0 = time.time()
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        acc = evaluate(model, val_dl, device)
        if acc > best:
            best, best_state, best_epoch = acc, copy.deepcopy(model.state_dict()), epoch
        print(f"{dataset} semente {seed} época {epoch:3d}/{epochs}: validação {acc:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = partial.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "initial": initial, "best": best, "best_state": best_state,
                    "best_epoch": best_epoch, "epoch": epoch, "rng": torch.get_rng_state()}, tmp)
        tmp.replace(partial)
    blob = {"state_dict": best_state, "initial_state_dict": initial, "val_acc": best, "epoch": best_epoch,
            "epochs": epochs, "mean": mean, "std": std, "train_idx": train_idx, "val_idx": val_idx,
            "seed": seed, "n_classes": n_classes, "size": size, "dataset": dataset}
    tmp = out.with_suffix(".tmp")
    torch.save(blob, tmp)
    tmp.replace(out)
    partial.unlink(missing_ok=True)
    return blob


def checkpoint_path(dataset: str, seed: int) -> Path:
    return Path("outputs") / "models" / dataset / f"seed{seed}.pt"


def load_or_train(dataset: str, seed: int, **kw) -> dict:
    path = checkpoint_path(dataset, seed)
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=False)
    return train_seed(dataset, seed, path, **kw)


def models_from(blob: dict, device: torch.device) -> tuple[torch.nn.Module, torch.nn.Module]:
    """(treinado, nao treinado com os mesmos pesos iniciais), ambos em modo de avaliacao."""
    trained, untrained = make_resnet(blob["n_classes"], blob["size"]), make_resnet(blob["n_classes"], blob["size"])
    trained.load_state_dict(blob["state_dict"])
    untrained.load_state_dict(blob["initial_state_dict"])
    return trained.to(device).eval(), untrained.to(device).eval()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None, help="padrao: 60 (120 no Pet)")
    ap.add_argument("--workers", type=int, default=2)  # cada processo reserva ~2,5 GB no Windows
    args = ap.parse_args()
    blob = load_or_train(args.dataset, args.seed, epochs=args.epochs, workers=args.workers)
    print(f"melhor validação {blob['val_acc']:.3f} na época {blob['epoch']}")


if __name__ == "__main__":
    main()
