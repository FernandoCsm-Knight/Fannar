"""Ablacoes da composicao (P2) e referencias de confianca e de vizinhanca (P1).

Mesmo protocolo das suites: mesmos modelos (o MLP de `src/tabular.py`, re-treinado com a mesma
semente, e os checkpoints de `src/train_images.py`), mesma amostra da Gram, alvo fixo e piso
cruzado. Muda so o que se compara (ver `src/ablation.py`):

  (a) composicao   produto de Hadamard × soma (= Gram da concatenacao) × produto sem T_a ×
                   produto sem J × sem os dois, e as fontes A, Ω e W isoladas;
  (b) confianca    AUC da margem geometrica para o acerto × probabilidade maxima do softmax, margem
                   dos logits, trust score e Mahalanobis (ativacoes do ultimo bloco);
  (c) vizinhanca   k-vizinhos nos logits e nas ativacoes do ultimo bloco.

O treino do MLP e deterministico na mesma maquina, mas nao entre GPUs: os valores da conjunta
podem diferir na terceira casa dos da suite.

Uso:
    python ablations.py --family tabular
    python ablations.py --family images                       # as dezesseis bases da suite
    python ablations.py --family images --datasets cifar100   # 8 sementes

Saidas em `outputs/ablations/<familia>/`: `runs/*.json` (retomavel), `summary.json`, `tables.md`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src import ablation as A
from src import suite as S
from src.sampling import gram_sample
from tabular_suite import add_reading_args


def _flat(a: np.ndarray) -> np.ndarray:
    return a.reshape(len(a), -1).astype(np.float64)


def run_tabular(name: str, seed: int, args, device: torch.device) -> dict:
    from src.tabular import extract, prepare

    d = prepare(name, seed, args, device)
    probs = d.probs(d.X_te, device)
    refs = S.behaviour_references(probs, d.y_te, d.n_classes)
    sample = gram_sample(d.y_te, d.n_classes, seed)
    Xs, ys = d.X_te[sample], d.y_te[sample]
    ext = extract(d.model, Xs, device, args.fixed_target)
    ext_u = extract(d.untrained, Xs, device, args.fixed_target)
    blocks = d.model.block_names
    ref = np.random.default_rng(seed).choice(len(d.X_tr), size=min(args.train_ref, len(d.X_tr)), replace=False)
    train_feats = extract(d.model, d.X_tr[ref], device, args.fixed_target)["sources"][blocks[-1]]["activations"]
    out = A.analyse(ext["sources"], ext_u["sources"], blocks, ys, ext["preds"], ext["logits"], refs,
                    _flat(ext["sources"][blocks[-1]]["activations"]), _flat(train_feats), d.y_tr[ref], args, device)
    return {"dataset": name, "seed": seed, "n_classes": d.n_classes, "blocks": blocks,
            "test_acc": float((probs.argmax(1) == d.y_te).mean()),
            "sample_errors": int((ext["preds"] != ys).sum()), **out}


def run_images(name: str, seed: int, args, device: torch.device) -> dict:
    from image_suite import test_probabilities
    from src.data_images import load_images, semantic_reference, tensors, train_val
    from src.sources import extract_sources
    from src.train_images import load_or_train, models_from

    blob = load_or_train(name, seed, workers=args.workers)
    data = load_images(name)
    model, untrained = models_from(blob, device)
    n_classes = blob["n_classes"]
    test = np.flatnonzero(data["split"] == 1)
    labels_te = data["labels"][test]
    probs = test_probabilities(model, data, test, blob, device, args.workers)
    refs = S.behaviour_references(probs, labels_te, n_classes, semantic_reference(name, data))

    def loader_of(idx):
        x = tensors(data, idx, blob["mean"], blob["std"])
        return DataLoader(TensorDataset(x, torch.from_numpy(data["labels"][idx])), batch_size=args.extract_batch)

    sample = test[gram_sample(labels_te, n_classes, seed)]
    labels = data["labels"][sample]
    blocks = model.block_names
    kw = dict(grid=args.grid, target=args.fixed_target)
    ext = extract_sources(model, loader_of(sample), blocks, device, **kw)
    ext_u = extract_sources(untrained, loader_of(sample), blocks, device, trained=False, **kw)
    train_idx, _ = train_val(data, seed)
    ref = np.random.default_rng(seed).choice(train_idx, size=min(args.train_ref, len(train_idx)), replace=False)
    ext_ref = extract_sources(model, loader_of(np.sort(ref)), [blocks[-1]], device, **kw)
    # media sobre as posicoes: o vetor que a cabeca le, e o espaco usual do Mahalanobis
    feats = ext.sources[blocks[-1]]["activations"].mean(-1).astype(np.float64)
    train_feats = ext_ref.sources[blocks[-1]]["activations"].mean(-1).astype(np.float64)
    out = A.analyse(ext.sources, ext_u.sources, blocks, labels, ext.preds, ext.logits, refs, feats, train_feats,
                    data["labels"][np.sort(ref)], args, device)
    return {"dataset": name, "seed": seed, "n_classes": n_classes, "blocks": blocks,
            "test_acc": float((probs.argmax(1) == labels_te).mean()),
            "sample_errors": int((ext.preds != labels).sum()), **out}


def describe(r: dict) -> str:
    mid = r["blocks"][len(r["blocks"]) // 2]
    m = r["metrics"][mid]
    return (f"AUC do acerto em {mid}: produto {m['joint']['correctness_auc']:.3f} soma "
            f"{m['additive']['correctness_auc']:.3f} | softmax {r['confidence']['softmax']:.3f} ")


def main() -> None:
    from src.data_images import DATASETS as IMAGE_DATASETS, SUITE
    from src.data_tabular import DATASETS as TABULAR_DATASETS
    from src.tabular import add_recipe_args

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", choices=("tabular", "images"), default="tabular")
    ap.add_argument("--datasets", nargs="+", default=None, help="padrao: as bases da suite da familia")
    ap.add_argument("--seeds", type=int, default=None, help="padrao: 3; 8 no Pet e no CIFAR-100")
    ap.add_argument("--train-ref", type=int, default=5000, help="amostras do treino para o trust score e o Mahalanobis")
    ap.add_argument("--grid", type=int, default=4)
    ap.add_argument("--extract-batch", type=int, default=50, help="lote da extracao nas imagens")
    ap.add_argument("--workers", type=int, default=2)  # cada processo reserva ~2,5 GB no Windows
    add_recipe_args(ap)
    add_reading_args(ap)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tabular = args.family == "tabular"
    names = args.datasets or list(TABULAR_DATASETS if tabular else SUITE)
    assert tabular or all(n in IMAGE_DATASETS for n in names), names
    in_suite = set(names) <= set(TABULAR_DATASETS if tabular else SUITE)
    tag = args.family if in_suite else "_".join(names)
    out = Path(args.out or f"outputs/ablations/{tag}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fn = run_tabular if tabular else run_images
    seeds = lambda n: args.seeds or (8 if n in ("pets", "cifar100") else 3)  # noqa: E731
    keys = [(n, s) for n in names for s in range(seeds(n))]
    runs = S.run_all(keys, lambda name, seed: fn(name, seed, args, device), out, describe)
    summary = A.summarize(runs)
    S.save_json(out / "summary.json", summary)
    A.write_tables(summary, out / "tables.md", f"Ablações da composição — {tag}")
    print(f"pronto: {out}/")


if __name__ == "__main__":
    main()
