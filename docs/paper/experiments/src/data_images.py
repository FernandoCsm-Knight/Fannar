"""Ponto unico de acesso as bases de imagens (Subsecao `subsec:dados`).

  suite      as dezesseis bases da suite de imagens: dez da Meta-Album Extended e seis da MedMNIST v2,
             em 64x64, com o canal replicado nas de um canal so e o treino subamostrado de forma
             estratificada para no maximo 30 000 imagens. A particao e a oficial na MedMNIST e
             60/15/25 estratificada na Meta-Album, que nao define uma (fixa, semente 0);
  pets       Oxford-IIIT Pet em 128x128, com as mascaras (P4, P5) -- `src/data_pets.py`;
  cifar100   CIFAR-100 em 32x32, com as superclasses (P7) -- `src/data_cifar.py`.

`load_images(nome)` devolve um dicionario com `images` (N, H, W, 3) uint8, `labels`, `split`
(0 = treino, 2 = validacao, 1 = teste; no Pet e no CIFAR-100 nao ha 2, e a validacao sao 10% do
treino oficial, sorteados por semente em `src/train_images.py`) e `classes`. A primeira chamada de
cada base monta um cache `.npz` em `outputs/`; as seguintes so o leem.

Onde ficam os dados brutos (`FANNAR_DATA`, padrao `~/Desktop/torch/data`):

  meta-album/<CODIGO>/labels.csv e images/   a versao Extended de cada base, no formato da Meta-Album
                                             (colunas FILE_NAME e CATEGORY), do estudo 318 do OpenML
                                             ou de https://meta-album.github.io;
  medmnist/                                  baixado pelo pacote `medmnist` (MedMNIST+, size = 64);
  AwA2/classes.txt e predicate-matrix-continuous.txt   os 85 atributos das 50 classes da AWA
                                             (Xian et al., 2019), so para P7.
"""

from __future__ import annotations

import os
import random
import re
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

DATA = Path(os.environ.get("FANNAR_DATA", Path.home() / "Desktop" / "torch" / "data"))
CACHE = Path("outputs") / "data"
SIZE = 64
MAX_TRAIN = 30000

META_ALBUM = ("PLK", "BTS", "PLT_NET", "INS_2", "PLT_VIL", "AWA", "RSICB", "RESISC", "FNG", "PRT")
MEDMNIST = {"PathMNIST": "pathmnist", "DermaMNIST": "dermamnist", "OCTMNIST": "octmnist",
            "BloodMNIST": "bloodmnist", "TissueMNIST": "tissuemnist", "OrganAMNIST": "organamnist"}
SUITE = (*META_ALBUM, *MEDMNIST)
DATASETS = (*SUITE, "pets", "cifar100")
EPOCHS = {"pets": 120}  # as demais: 60
TRAIN, TEST, VAL = 0, 1, 2


def load_images(name: str) -> dict:
    if name == "pets":
        from .data_pets import load_pets
        return load_pets()
    if name == "cifar100":
        from .data_cifar import load_cifar100
        return load_cifar100()
    if name not in SUITE:
        raise KeyError(name)
    cache = CACHE / f"{name}_{SIZE}.npz"
    if not cache.exists():
        data = _meta_album(name) if name in META_ALBUM else _medmnist(name)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **data)
    blob = np.load(cache)
    return {k: blob[k] for k in blob.files}


def _cap_train(labels: np.ndarray, split: np.ndarray) -> np.ndarray:
    """Mascara das imagens mantidas: o treino subamostrado de forma estratificada para MAX_TRAIN."""
    keep = np.ones(len(labels), dtype=bool)
    train = np.flatnonzero(split == TRAIN)
    if len(train) > MAX_TRAIN:
        kept, _ = train_test_split(train, train_size=MAX_TRAIN, stratify=labels[train], random_state=0)
        keep[np.setdiff1d(train, kept)] = False
    return keep


def _load_one(args: tuple[str, int]):
    from PIL import Image
    path, size = args
    warnings.filterwarnings("ignore")
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((size, size), Image.BICUBIC), dtype=np.uint8)


def _meta_album(code: str) -> dict:
    import pandas as pd
    root = DATA / "meta-album" / code
    table = pd.read_csv(root / "labels.csv")
    classes = np.array(sorted(table["CATEGORY"].astype(str).unique()))
    labels = np.searchsorted(classes, table["CATEGORY"].astype(str).to_numpy()).astype(np.int64)
    idx = np.arange(len(labels))
    rest, test = train_test_split(idx, test_size=0.25, stratify=labels, random_state=0)
    train, val = train_test_split(rest, test_size=0.15 / 0.75, stratify=labels[rest], random_state=0)
    split = np.full(len(labels), TRAIN, dtype=np.int64)
    split[val], split[test] = VAL, TEST
    keep = np.flatnonzero(_cap_train(labels, split))
    files = [str(root / "images" / f) for f in table["FILE_NAME"].to_numpy()[keep]]
    with ProcessPoolExecutor(min(6, os.cpu_count() or 1)) as pool:  # cada processo importa o torch
        images = np.stack(list(pool.map(_load_one, [(f, SIZE) for f in files], chunksize=256)))
    return {"images": images, "labels": labels[keep], "split": split[keep], "classes": classes}


def _medmnist(name: str) -> dict:
    import medmnist
    flag = MEDMNIST[name]
    info = medmnist.INFO[flag]
    cls = getattr(medmnist, info["python_class"])
    root = DATA / "medmnist"
    root.mkdir(parents=True, exist_ok=True)
    parts = [cls(split=s, download=True, size=SIZE, root=str(root)) for s in ("train", "val", "test")]
    images = np.concatenate([p.imgs for p in parts])
    if images.ndim == 3:  # um canal so: replicado nos tres
        images = np.repeat(images[..., None], 3, axis=-1)
    labels = np.concatenate([np.asarray(p.labels).reshape(-1) for p in parts]).astype(np.int64)
    split = np.concatenate([np.full(len(p.labels), s) for p, s in zip(parts, (TRAIN, VAL, TEST))]).astype(np.int64)
    keep = _cap_train(labels, split)
    classes = np.array([info["label"][str(c)] for c in range(len(info["label"]))])
    return {"images": images[keep].astype(np.uint8), "labels": labels[keep], "split": split[keep], "classes": classes}


# --------------------------------------------------------------------------
# referencias semanticas (P7)
# --------------------------------------------------------------------------


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def awa_attributes(classes) -> np.ndarray:
    """(Q, 85) atributos continuos das classes da AWA, na ordem de `classes`."""
    root = DATA / "AwA2"
    names = [line.split()[-1] for line in (root / "classes.txt").read_text().splitlines() if line.strip()]
    matrix = np.loadtxt(root / "predicate-matrix-continuous.txt")
    row = {_norm(n): k for k, n in enumerate(names)}
    missing = [c for c in classes if _norm(c) not in row]
    assert not missing, f"classes da AWA sem atributos: {missing}"
    return matrix[[row[_norm(c)] for c in classes]]


def semantic_reference(name: str, data: dict) -> dict | None:
    """A referencia de P7: superclasses no CIFAR-100, similaridade dos atributos na AWA, ou None.

    Na AWA, a similaridade entre duas classes e a correlacao de Pearson entre os seus vetores de
    85 atributos.
    """
    if name == "cifar100":
        coarse = np.full(len(data["classes"]), -1)
        for c in range(len(coarse)):
            values = np.unique(data["coarse"][data["labels"] == c])
            assert len(values) == 1, f"classe {c} em mais de uma superclasse"
            coarse[c] = values[0]
        return {"kind": "auc", "matrix": coarse[:, None] == coarse[None, :]}
    if name == "AWA":
        return {"kind": "spearman", "matrix": np.corrcoef(awa_attributes(data["classes"]))}
    return None


# --------------------------------------------------------------------------
# particao, normalizacao e carregamento
# --------------------------------------------------------------------------


def train_val(data: dict, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Indices de treino e validacao: os da base, ou 10% estratificados do treino oficial."""
    if (data["split"] == VAL).any():
        return np.flatnonzero(data["split"] == TRAIN), np.flatnonzero(data["split"] == VAL)
    trainval = np.flatnonzero(data["split"] == TRAIN)
    return tuple(train_test_split(trainval, test_size=0.1, stratify=data["labels"][trainval], random_state=seed))


def channel_stats(images: np.ndarray, chunk: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    total, sq, count = np.zeros(3), np.zeros(3), 0
    for s in range(0, len(images), chunk):
        x = images[s : s + chunk].astype(np.float64) / 255.0
        total += x.sum((0, 1, 2))
        sq += (x**2).sum((0, 1, 2))
        count += x.shape[0] * x.shape[1] * x.shape[2]
    mean = total / count
    return mean.astype(np.float32), np.sqrt(np.maximum(sq / count - mean**2, 1e-12)).astype(np.float32)


class ImageDataset(Dataset):
    """Em memoria. `train=True` liga o aumento de dados: recorte aleatorio (com preenchimento por
    reflexao de 1/8 do lado) e espelhamento horizontal, e nada mais. A avaliacao nao e aumentada."""

    def __init__(self, images, labels, mean, std, train: bool = False) -> None:
        self.images, self.labels = images, labels
        self.mean, self.std = np.asarray(mean, np.float32), np.asarray(std, np.float32)
        self.train, self.pad = train, images.shape[1] // 8

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        img = self.images[i]
        if self.train:
            s, p = img.shape[0], self.pad
            padded = np.pad(img, ((p, p), (p, p), (0, 0)), mode="reflect")
            r, c = random.randint(0, 2 * p), random.randint(0, 2 * p)
            img = padded[r : r + s, c : c + s]
            if random.random() < 0.5:
                img = img[:, ::-1]
        x = (img.astype(np.float32) / 255.0 - self.mean) / self.std
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))), int(self.labels[i])


def make_loader(ds: Dataset, batch_size: int, shuffle: bool = False, drop_last: bool = False,
                workers: int = 4) -> DataLoader:
    """DataLoader com workers persistentes; `fork` onde houver (os workers herdam as imagens sem
    serializa-las; no Windows o `spawn` serializa o dataset uma vez por worker)."""
    kw = {"num_workers": workers, "persistent_workers": workers > 0, "pin_memory": torch.cuda.is_available()}
    if workers > 0 and "fork" in torch.multiprocessing.get_all_start_methods():
        kw["multiprocessing_context"] = "fork"
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last, **kw)


def tensors(data: dict, idx: np.ndarray, mean, std) -> torch.Tensor:
    """As imagens de `idx`, normalizadas e sem aumento, num tensor so (amostras da Gram)."""
    ds = ImageDataset(data["images"][idx], data["labels"][idx], mean, std)
    return torch.stack([ds[i][0] for i in range(len(ds))])
