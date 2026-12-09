"""Oxford-IIIT Pet: 37 racas de gatos e cachorros, com mascara de segmentacao por imagem.

A base fica fora do repositorio, em `$FANNAR_DATA/oxford-iiit-pet` (`images/`, `annotations/`). Cada imagem e reduzida pelo lado menor e recortada no
centro em `size` x `size`; a mascara (trimap: 1 = animal, 2 = fundo, 3 = borda) recebe o mesmo
recorte, com interpolacao do vizinho mais proximo, e a borda conta como animal. O resultado
vai para um `.npz` em `outputs/` e as execucoes seguintes nao tocam mais nos JPGs.

A tarefa sao as **37 racas**, e nao gato × cachorro: com duas classes a margem contrastiva se
reduz a diferenca entre dois logits e varias leituras viram tautologia. A particao e a
oficial da base (`trainval.txt`, `test.txt`), de modo que o teste nunca foi visto no treino.
A mascara nunca entra no treino: e so a verdade externa para conferir o que o metodo aponta.
"""

from __future__ import annotations

import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from .data_images import DATA

ROOT = DATA / "oxford-iiit-pet"
SIZE = 128


def _read_split(root: Path, name: str) -> list[tuple[str, int, int]]:
    """(nome, classe 0..36, especie 0 = gato / 1 = cachorro) de uma lista oficial."""
    out = []
    for line in (root / "annotations" / f"{name}.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        stem, cls, species, _ = line.split()
        out.append((stem, int(cls) - 1, int(species) - 1))
    return out


def _center_square(im: Image.Image, size: int, resample) -> Image.Image:
    w, h = im.size
    scale = size / min(w, h)
    im = im.resize((max(size, round(w * scale)), max(size, round(h * scale))), resample)
    w, h = im.size
    left, top = (w - size) // 2, (h - size) // 2
    return im.crop((left, top, left + size, top + size))


def _load_one(args: tuple[str, str, int]):
    image_path, mask_path, size = args
    warnings.filterwarnings("ignore")
    try:
        with Image.open(image_path) as im:
            img = np.asarray(_center_square(im.convert("RGB"), size, Image.BICUBIC), dtype=np.uint8)
        with Image.open(mask_path) as m:
            tri = np.asarray(_center_square(m, size, Image.NEAREST), dtype=np.uint8)
        return img, (tri != 2).astype(np.uint8)  # animal e borda = 1, fundo = 0
    except Exception:
        return None


def build_cache(root: Path = ROOT, size: int = SIZE, cache: Path | None = None) -> Path:
    cache = cache or Path("outputs") / f"pets_{size}.npz"
    rows = [(*r, 0) for r in _read_split(root, "trainval")] + [(*r, 1) for r in _read_split(root, "test")]
    jobs = [(str(root / "images" / f"{s}.jpg"), str(root / "annotations" / "trimaps" / f"{s}.png"), size)
            for s, *_ in rows]
    with ProcessPoolExecutor() as pool:
        loaded = list(pool.map(_load_one, jobs, chunksize=64))
    keep = [i for i, x in enumerate(loaded) if x is not None]
    names = {}
    for s, cls, *_ in rows:
        names.setdefault(cls, "_".join(s.split("_")[:-1]))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache,
        images=np.stack([loaded[i][0] for i in keep]),
        masks=np.stack([loaded[i][1] for i in keep]),
        labels=np.asarray([rows[i][1] for i in keep], dtype=np.int64),
        species=np.asarray([rows[i][2] for i in keep], dtype=np.int64),
        split=np.asarray([rows[i][3] for i in keep], dtype=np.int64),
        names=np.asarray([rows[i][0] for i in keep]),
        classes=np.asarray([names[c] for c in sorted(names)]),
        skipped=np.asarray([rows[i][0] for i in range(len(rows)) if loaded[i] is None]),
    )
    print(f"{len(keep)} imagens em {cache}; ignoradas: {len(rows) - len(keep)}")
    return cache


def load_pets(size: int = SIZE, cache: Path | None = None) -> dict:
    """Imagens, mascaras, rotulos, especie, particao (0 treino, 1 teste) e nomes das classes."""
    cache = cache or Path("outputs") / f"pets_{size}.npz"
    if not cache.exists():
        build_cache(size=size, cache=cache)
    blob = np.load(cache)
    return {k: blob[k] for k in blob.files}
