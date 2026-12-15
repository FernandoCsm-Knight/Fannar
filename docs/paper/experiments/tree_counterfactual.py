"""Estudo de caso: construcao do contrafactual (P5) na arvore de decisao e na floresta aleatoria.

Pares como em `tree_case_study.py`. O Algoritmo `alg:contrafactual` (valores-alvo dos 5 objetos preditos na
classe de j mais proximos de i na Gram conjunta da ultima profundidade; sem campo, pois a arvore nao e
diferenciavel: o atributo do passo e o de maior ganho pela derivada do kernel na representacao ao levar
cada atributo a cada valor de vizinho, com as fontes da arvore na ultima profundidade e o centroide de c_j
nos objetos da amostra da Gram preditos c_j; o passo fica se aumentar k̄_{c_j}) e comparado a:

  DiCE              metodo genetico (Mothilal et al., 2020); o contrafactual valido mais esparso e a media
                    dos validos;
  Feature Tweaking  Tolomei et al. (2017): desloca a amostra para dentro das folhas da classe alvo.

No HELOC, os atributos imutaveis ficam congelados no Algoritmo e no DiCE (que admitem a restricao); no
Feature Tweaking, que nao a admite, os contrafactuais que os alteram contam como invalidos. Medidas: validade, atributos alterados, distancia L1 padronizada, plausibilidade,
avaliacoes do modelo e tempo. Nas bases com F ≤ 24, os atributos alterados tambem em relacao ao minimo exato
(o menor subconjunto de atributos levados a x̄, a media dos 5 vizinhos, que muda a predicao, por
enumeracao): as tecnicas que nao caminham em direcao a x̄ podem ficar abaixo dele. Com `--reuse-from`, o
DiCE e o Feature Tweaking sao lidos das rodadas anteriores (mesmos pares).

Uso:
    python tree_counterfactual.py
    python tree_counterfactual.py --datasets heloc --seeds 1 --pairs 20
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src import suite as S
from src import trees as T
from src.attributions import build_dice, dice_counterfactuals
from src.data_tabular import DATASETS, feature_names, load_tabular, split, standardize
from src.pairs import (CountingPredict, cf_metrics, class_similarity, counterfactual, minimal_flip, normalize_rows,
                       representation_gain, select_pairs, timed)
from src.sampling import gram_sample

METHODS = ("Algoritmo", "DiCE (mais esparso)", "DiCE (média)", "Feature Tweaking")
METRICS = {"validade": ("valid", True), "atributos alterados": ("n_changed", False),
           "alterados além do mínimo": ("excess", False), "L1": ("l1", False),
           "plausibilidade": ("plausibility", False), "avaliações": ("evaluations", False),
           "tempo (s)": ("seconds", False)}


def run_model(name, kind, X_tr, y_tr, X_va, y_va, X_te, Xs_te, y_te, scale, seed, args, old=None) -> dict:
    model, _, leaf = T.fit(kind, X_tr, y_tr, X_va, y_va, seed)
    geo = T.Geometry(model, scale)
    full = geo.max_depth
    preds, preds_tr = model.predict(X_te), model.predict(X_tr)
    rng = np.random.default_rng(seed)
    F = X_te.shape[1]
    allowed = T.mutable_indices(name, feature_names(name))
    frozen = np.setdiff1d(np.arange(F), allowed)
    base_predict = lambda Z: model.predict(np.asarray(Z, np.float32))  # noqa: E731
    dice = None if (args.no_dice or old is not None) else build_dice(model, X_tr, y_tr, seed)
    source, targets = T.pair_rule(name, preds, y_te)
    pool = {c: (np.flatnonzero(preds == c), geo.encode(X_te[preds == c], full)) for c in np.unique(preds)}
    encode = lambda X: {k: normalize_rows(v) for k, v in geo.encode(np.asarray(X), full).items()}  # noqa: E731
    sample = gram_sample(np.searchsorted(model.classes_, y_te), len(model.classes_), seed)
    ref_all = encode(X_te[sample])
    records = []
    for n_pair, (i, j) in enumerate(select_pairs(preds, y_te, Xs_te, rng, args.pairs, source, targets)):
        xi, cj = X_te[i].astype(np.float64), preds[j]
        idx, enc = pool[cj]
        d = geo.joint_distance(geo.cos_from(geo.encode(xi[None], full), enc), args.shift)[0]
        S_ = X_te[idx[np.argsort(d)[: args.k_target]]].astype(np.float64)
        mu = S_.mean(0)
        target_train = X_tr[preds_tr == cj]
        if old is not None:  # o minimo so depende de x_i, de x̄ e do modelo: o mesmo da rodada anterior
            k_min = old["pairs"][n_pair]["k_min"]
        else:
            k_min = minimal_flip(base_predict, xi, mu, cj, allowed) if F <= args.max_exact else None
        res = {}

        predict = CountingPredict(base_predict)
        evals = [0]

        in_class = preds[sample] == cj
        ref = {k: v[in_class] for k, v in ref_all.items()} if in_class.any() else encode(S_)

        def gain(x, cand):
            evals[0] += len(cand) + 1
            u = encode(np.concatenate([x[None], cand]))
            return representation_gain({k: v[:1] for k, v in u.items()}, {k: v[1:] for k, v in u.items()}, ref,
                                       args.shift)

        def score(Z):
            evals[0] += len(Z)
            return class_similarity(encode(Z), ref, args.shift)

        (x, _, valid), sec = timed(counterfactual, predict, xi, S_, cj, allowed, score, None, gain, "seq", rng)
        res["Algoritmo"] = cf_metrics(x, xi, valid, scale, target_train, sec, predict.calls + evals[0])

        if dice is not None:
            cfs, sec = timed(dice_counterfactuals, dice, xi, cj, args.dice_cfs, allowed if len(frozen) else None)
            ok = [c for c in cfs if base_predict(c[None])[0] == cj and not np.any(np.abs(c[frozen] - xi[frozen]) > 1e-9)]
            ms = [cf_metrics(c, xi, True, scale, target_train, sec) for c in ok]
            fail = cf_metrics(xi, xi, False, scale, target_train, sec)
            res["DiCE (mais esparso)"] = min(ms, key=lambda m: (m["n_changed"], m["l1"])) if ms else fail
            res["DiCE (média)"] = ({k: (float(np.mean([m[k] for m in ms])) if k != "valid" else True) for k in ms[0]}
                                   if ms else fail)

        if old is not None:
            o = old["pairs"][n_pair]
            assert (o["i"], o["j"]) == (int(i), int(j)), f"{name} {kind}: pares diferentes da rodada anterior"
            res |= {m: o["methods"][m] for m in METHODS[1:] if m in o["methods"]}
        else:
            (x_ft, ev), sec = timed(T.feature_tweaking, model, xi, cj, scale, frozen=frozen)
            ok = x_ft is not None and not np.any(np.abs(x_ft[frozen] - xi[frozen]) > 1e-9)
            res["Feature Tweaking"] = cf_metrics(x_ft if ok else xi, xi, ok, scale, target_train, sec, ev)

        for m in res.values():
            m["excess"] = float(m["n_changed"] - k_min) if (k_min is not None and m["valid"]) else float("nan")
        records.append({"i": int(i), "j": int(j), "k_min": k_min, "methods": res})
    compare = {}
    for metric, (key, higher) in METRICS.items():
        values = {}
        for method in METHODS:
            vs = [r["methods"][method] for r in records if method in r["methods"]]
            vs = vs if key == "valid" else [v for v in vs if v["valid"]]  # as demais: so os validos
            vals = [v[key] for v in vs if key in v and np.isfinite(v[key])]
            if vals:
                values[method] = float(np.mean(vals))
        if "Algoritmo" in values and len(values) > 1:
            compare[f"{kind}/{metric}"] = {"ours": "Algoritmo", "higher": higher, "values": values}
    return {"min_leaf": leaf, "test_acc": float((preds == y_te).mean()), "n_pairs": len(records),
            "pairs": records, "compare": compare}


def run_one(name: str, seed: int, args) -> dict:
    X, y = load_tabular(name)
    tr, va, te = split(y, seed)
    X_tr, X_va, X_te = X[tr].astype(np.float64), X[va].astype(np.float64), X[te].astype(np.float64)
    _, _, Xs_te = standardize(X[tr], X[va], X[te])
    scale = np.maximum(X_tr.std(0), 1e-6)
    result = {"dataset": name, "seed": seed, "models": {}, "compare": {}}
    old = None
    if args.reuse_from:
        import json
        old = json.loads((Path(args.reuse_from) / f"{name}_s{seed}.json").read_text(encoding="utf-8"))["models"]
    for kind in args.models:
        r = run_model(name, kind, X_tr, y[tr], X_va, y[va], X_te, Xs_te, y[te], scale, seed, args,
                      None if old is None else old[kind])
        result["compare"] |= r.pop("compare")
        result["models"][kind] = r
    result["test_acc"] = result["models"][args.models[0]]["test_acc"]
    return result


def write_report(runs: list[dict], args, out: Path) -> None:
    names = list(dict.fromkeys(r["dataset"] for r in runs))
    L = ["# Estudo de caso — construção do contrafactual\n",
         "Média entre sementes por base (medidas além da validade só sobre os contrafactuais válidos). "
         "Testes em `python stats.py`.\n"]
    for kind in args.models:
        for metric in METRICS:
            key = f"{kind}/{metric}"
            if not any(key in r["compare"] for r in runs):
                continue
            L += [f"## {kind}: {metric}\n", "| base | " + " | ".join(METHODS) + " |", "|---|" + "---|" * len(METHODS)]
            for n in names:
                rs = [r["compare"][key]["values"] for r in runs if r["dataset"] == n and key in r["compare"]]
                cells = [np.nanmean([v.get(m, np.nan) for v in rs]) if rs else np.nan for m in METHODS]
                L.append(f"| {n} | " + " | ".join("—" if not np.isfinite(c) else f"{c:.3f}".replace(".", ",")
                                                  for c in cells) + " |")
            L.append("")
    (out / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=[*DATASETS, "heloc"])
    ap.add_argument("--models", nargs="+", default=["árvore", "floresta"], choices=("árvore", "floresta"))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--pairs", type=int, default=100)
    ap.add_argument("--k-target", type=int, default=5)
    ap.add_argument("--max-exact", type=int, default=24)
    ap.add_argument("--dice-cfs", type=int, default=5)
    ap.add_argument("--no-dice", action="store_true")
    ap.add_argument("--reuse-from", default=None, help="pasta runs/ de onde ler o DiCE e o Feature Tweaking")
    ap.add_argument("--shift", type=float, default=1.0)
    ap.add_argument("--out", default="outputs/tree_counterfactual")
    args = ap.parse_args()

    out = Path(args.out)
    keys = [(n, s) for n in args.datasets for s in range(args.seeds)]
    describe = lambda r: " ".join(  # noqa: E731
        f"{k}: validade " + " ".join(f"{m} {r['compare'].get(f'{k}/validade', {}).get('values', {}).get(m, np.nan):.2f}"
                                     for m in ("Algoritmo", "Feature Tweaking")) for k in r["models"]) + " "
    runs = S.run_all(keys, lambda n, s: run_one(n, s, args), out, describe)
    write_report(runs, args, out)
    print(f"pronto: {out}/")


if __name__ == "__main__":
    main()
