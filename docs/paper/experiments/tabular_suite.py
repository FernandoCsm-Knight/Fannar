"""Suite tabular: P1, P2 (fontes isoladas), P3 e P6 nas quinze bases, com o MLP residual.

Por base e semente: treina o MLP (`src/tabular.py`), tira a amostra da Gram do teste
(n = max(500, 10Q), `src/sampling.py`), extrai A, Ω (alvo fixo, classe 0) e W de cada bloco no
modelo treinado e no nao treinado, e mede as leituras de `src/suite.py`, com a datacao por
intervencao (σ ∈ {1, 2, 4}). As ablacoes da composicao e as referencias de P1 ficam em `ablations.py`.

Uso:
    python tabular_suite.py
    python tabular_suite.py --datasets letter segment --seeds 1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src import plots_suite as P
from src import suite as S
from src.data_tabular import DATASETS
from src.sampling import gram_sample
from src.tabular import add_recipe_args, extract, prepare


def add_reading_args(ap) -> None:
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--shift", type=float, default=1.0, help="deslocamento por J da eq. `componente`")
    ap.add_argument("--min-errors", type=int, default=10, help="minimo de erros e acertos para as AUCs")
    ap.add_argument("--fixed-target", type=int, default=0)


def run_one(name: str, seed: int, args, device: torch.device) -> dict:
    d = prepare(name, seed, args, device)
    probs = d.probs(d.X_te, device)
    refs = S.behaviour_references(probs, d.y_te, d.n_classes)
    sample = gram_sample(d.y_te, d.n_classes, seed)
    Xs, ys = d.X_te[sample], d.y_te[sample]
    blocks = d.model.block_names
    flips = S.flip_rates(d.model, torch.from_numpy(Xs), device, args.sigmas, seed)
    stability = [1.0 - flips[f"{b}@2"] for b in blocks]
    ext = extract(d.model, Xs, device, args.fixed_target)
    ext_u = extract(d.untrained, Xs, device, args.fixed_target)
    out = S.analyse(ext["sources"], ext_u["sources"], blocks, ys, ext["preds"], refs, stability, args, device)
    return {"dataset": name, "seed": seed, "n_classes": d.n_classes, "val_acc": d.val_acc, "epochs": d.epochs,
            "test_acc": float((probs.argmax(1) == d.y_te).mean()), "n_sample": len(ys), "blocks": blocks,
            "flip": flips, "sample_errors": int((ext["preds"] != ys).sum()), **out}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--sigmas", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    add_recipe_args(ap)
    add_reading_args(ap)
    ap.add_argument("--out", default="outputs/tabular_suite")
    args = ap.parse_args()

    out = Path(args.out)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    keys = [(name, seed) for name in args.datasets for seed in range(args.seeds)]
    runs = S.run_all(keys, lambda name, seed: run_one(name, seed, args, device), out, S.describe_suite)
    S.report(runs, out, "Suíte tabular — espaço de representação", P.plot_suite)
    print(f"pronto: {out}/")


if __name__ == "__main__":
    main()
