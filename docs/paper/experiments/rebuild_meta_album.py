"""Reconstroi a partir das fontes originais as bases da Meta-Album cujo arquivo Extended no OpenML esta truncado.

Os arquivos de INS_2 (OpenML 44326) e PLT_NET (44327) no OpenML terminam no meio de uma imagem. Este
script refaz a versao Extended a partir da base original, com o pre-processamento descrito pela Meta-Album,
e usa o `labels_full.csv` oficial (a tabela de rotulos do OpenML, que esta integra) como lista de arquivos
e de classes:

  INS_2    IP102, parte de classificacao (75 222 imagens, 102 classes): recorte no maior quadrado central e
           reducao para 128x128 com antialiasing;
  PLT_NET  Pl@ntNet-300K v1 (Zenodo 4726653): as 25 classes do `labels_full.csv`, recorte no maior
           quadrado central e reducao para 128x128 com INTER_AREA.

A saida e `$FANNAR_DATA/meta-album/<CODIGO>/labels.csv` e `images/`, o formato lido por
`src/data_images.py`. O nome da classe de cada imagem e conferido contra o rotulo da fonte original.

Uso: python rebuild_meta_album.py INS_2 <pasta do IP102 com classes.txt e INS_2/{images,train.txt,...}>
     python rebuild_meta_album.py PLT_NET <pasta plantnet_300K com images/ e os dois .json>
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(os.environ.get("FANNAR_DATA", Path.home() / "Desktop" / "torch" / "data"))
SIZE = 128


def _square(args: tuple[str, str, str]) -> bool:
    """Recorta o maior quadrado central e reduz para SIZE x SIZE (Lanczos = antialiasing; INTER_AREA no PLT_NET)."""
    from PIL import Image
    src, dst, mode = args
    with Image.open(src) as im:
        im = im.convert("RGB")
        w, h = im.size
        s = min(w, h)
        left, top = (w - s) // 2, (h - s) // 2
        im = im.crop((left, top, left + s, top + s))
        if mode == "area":
            import cv2
            arr = cv2.resize(np.asarray(im), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            Image.fromarray(arr).save(dst, quality=95)
        else:
            im.resize((SIZE, SIZE), Image.LANCZOS).save(dst, quality=95)
    return True


def _write(code: str, table: pd.DataFrame, sources: dict[str, Path], mode: str, workers: int) -> None:
    out = DATA / "meta-album" / code
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    missing = [f for f in table["FILE_NAME"] if f not in sources]
    assert not missing, f"{len(missing)} arquivos do labels_full.csv sem fonte, ex.: {missing[:3]}"
    jobs = [(str(sources[f]), str(images / f), mode) for f in table["FILE_NAME"]]
    with ProcessPoolExecutor(workers) as pool:
        done = sum(pool.map(_square, jobs, chunksize=256))
    table.to_csv(out / "labels.csv", index=False)
    print(f"{code}: {done} imagens, {table['CATEGORY'].nunique()} classes -> {out}")


def ins_2(root: Path, workers: int) -> None:
    official = pd.read_csv(DATA / "meta-album" / "INS_2" / "labels_full.csv")
    names = {}
    for line in (root / "classes.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            idx, name = line.strip().split(None, 1)
            names[int(idx) - 1] = name.strip()
    label = {}
    for part in ("train", "val", "test"):
        for line in (root / "INS_2" / f"{part}.txt").read_text().splitlines():
            if line.strip():
                f, y = line.split()
                label[f] = int(y)
    norm = lambda s: " ".join(str(s).lower().split())
    wrong = [(f, c, names[label[f]]) for f, c in zip(official["FILE_NAME"], official["CATEGORY"])
             if norm(names[label[f]]) != norm(c)]
    assert not wrong, f"{len(wrong)} rotulos divergentes, ex.: {wrong[:3]}"
    sources = {f: root / "INS_2" / "images" / f for f in official["FILE_NAME"]}
    _write("INS_2", official, sources, "lanczos", workers)


def plt_net(root: Path, workers: int) -> None:
    import json
    official = pd.read_csv(DATA / "meta-album" / "PLT_NET" / "labels_full.csv")
    meta = json.loads((root / "plantnet300K_metadata.json").read_text(encoding="utf-8"))
    names = json.loads((root / "plantnet300K_species_id_2_name.json").read_text(encoding="utf-8"))
    binomial = lambda s: "_".join(str(s).replace("_", " ").split()[:2]).lower()
    wrong = [(f, c, names[meta[f[:-4]]["species_id"]]) for f, c in zip(official["FILE_NAME"], official["CATEGORY"])
             if binomial(names[meta[f[:-4]]["species_id"]]) != binomial(c)]
    assert not wrong, f"{len(wrong)} rotulos divergentes, ex.: {wrong[:3]}"
    sources = {}
    for f in official["FILE_NAME"]:
        d = meta[f[:-4]]
        path = root / "images" / d["split"] / d["species_id"] / f
        if path.exists():
            sources[f] = path
    _write("PLT_NET", official, sources, "area", workers)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("code", choices=["INS_2", "PLT_NET"])
    ap.add_argument("root", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    {"INS_2": ins_2, "PLT_NET": plt_net}[args.code](args.root, args.workers)
