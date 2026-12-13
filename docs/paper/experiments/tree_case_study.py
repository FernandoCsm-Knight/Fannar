"""Estudo de caso: P1, P6 e a atribuicao contrastiva de P5 numa arvore de decisao e numa floresta aleatoria.

Fontes, blocos e piso em `src/trees.py`. Por base e semente, para cada modelo:

  P1   k-vizinhos contra a predicao, AUC da margem geometrica para o acerto e Spearman com a confusao
       suave, por bloco, na conjunta, em cada fonte isolada e no piso (rotulos embaralhados); referencias:
       a proximidade da floresta (fracao de arvores com a mesma folha), a fracao de votos da classe
       predita como preditora do acerto e os k-vizinhos na entrada padronizada.
  P6   a datacao por intervencao e a concordancia entre a predicao truncada em ℓ (pela distribuicao de
       classes do no alcancado) e a completa; Spearman com a curva de k-vizinhos, bruto e sem tendencia.
       Na arvore, por par, a profundidade em que o atributo do no de separacao passa a ser o primeiro do
       ranking contra a profundidade da separacao.
  P5   pares sobre as predicoes do proprio modelo (no HELOC, i corretamente Bad e j Good), ranking da
       conjunta na ultima profundidade, contra: SHAP contrastivo (TreeSHAP exato com x_j de fundo, o teto),
       LIME contrastivo, DiCE (genetico) e as formas usuais do SHAP e do LIME, |Δx|, aleatoria e o piso.
       Medidas: area de trocas em direcao a j; trocas alem do minimo exato em direcao ao alvo x̄ do
       Algoritmo (F ≤ 24); posicao do atributo de separacao (arvore); precisao@4 (dados sinteticos). Na
       arvore, o metodo e repetido sem a fonte de caminho.

Uso:
    python tree_case_study.py                                   # suite tabular + HELOC
    python tree_case_study.py --datasets synthetic --out outputs/tree_case_synthetic
    python tree_case_study.py --datasets heloc --seeds 1 --pairs 20 --no-dice
    python tree_case_study.py --rescore      # refaz so o que depende do ranking do metodo nas execucoes gravadas
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src import suite as S
from src import trees as T
from src.attributions import build_dice, dice_counterfactuals, dice_scores, lime_contrastive, lime_explainer, lime_usual
from src.data_tabular import DATASETS, INFORMATIVE, feature_names, load_tabular, split, standardize
from src.geometry import euclidean, gram_distance
from src.pairs import area, minimal_flip, order_of, pair_scores, precision_at, random_differing, select_pairs, swap_curve
from src.sampling import gram_sample
from src.spectral import auc

MODELS = ("árvore", "floresta")
P1_READINGS = ("knn_pred", "correctness_auc", "confusion_soft")
REFERENCES = ("SHAP contrastivo", "LIME contrastivo", "DiCE", "SHAP usual", "LIME usual", "|Δx|", "aleatória", "piso")


def p1_and_p6(model, floor, geo, geo_u, X_te, Xs_te, y_te, preds, probs, seed, args) -> dict:
    n_classes = probs.shape[1]
    refs = S.behaviour_references(probs, np.searchsorted(model.classes_, y_te), n_classes)
    sample = gram_sample(y_te, n_classes, seed)
    Xs, ys, ps = X_te[sample], np.searchsorted(model.classes_, y_te[sample]), np.searchsorted(model.classes_, preds[sample])
    blocks = geo.blocks()
    metrics, flo, agreement = {}, {}, []
    for ell in blocks:
        g = geo.grams(Xs, ell, args.shift)
        g_u = geo_u.grams(Xs, min(ell, geo_u.max_depth), args.shift)
        metrics[str(ell)] = {rep: S.readings(gram_distance(g[rep]), None, ys, ps, n_classes, args, refs, g["_raw"][rep],
                                             P1_READINGS) for rep in ("joint", *T.SOURCES)}
        flo[str(ell)] = S.readings(gram_distance(g_u["joint"]), None, ys, ps, n_classes, args, refs, g_u["_raw"]["joint"],
                                   P1_READINGS)
        agreement.append(float((geo.truncated_predict(X_te, ell) == preds).mean()))
    prox = geo.leaf_gram(Xs)
    baselines = {"proximidade": S.readings(gram_distance(prox), None, ys, ps, n_classes, args, refs, None, P1_READINGS),
                 "entrada": S.readings(euclidean(Xs_te[sample]), None, ys, ps, n_classes, args, refs, None, P1_READINGS)}
    votes = probs[sample].max(1)
    enough = args.min_errors <= int((ps != ys).sum()) <= len(ys) - args.min_errors
    baselines["votos"] = {"correctness_auc": auc(votes, ps == ys) if enough else float("nan")}
    curve = [metrics[str(ell)]["joint"]["knn_pred"] for ell in blocks]
    return {"blocks": [str(b) for b in blocks], "metrics": metrics, "floor": flo, "baselines": baselines,
            "truncation_agreement": agreement, "dating": S.dating(agreement, curve),
            "sample_errors": int((ps != ys).sum())}


def method_scores(geo, xi, xj, depths, only=T.SOURCES, shift=1.0) -> dict:
    """{profundidade: w_f} no kernel conjunto (Equacao `eq:w_f`), k = 1 − d²/2."""
    kern = lambda X, R: {ell: 1.0 - 0.5 * geo.distances(X, R, ell, only, shift) ** 2 for ell in depths}  # noqa: E731
    return pair_scores(kern, xi, xj)


def p5(name, kind, model, floor, geo, geo_u, X_tr, y_tr, X_te, Xs_te, y_te, preds, seed, args, features) -> dict:
    rng = np.random.default_rng(seed)
    F = X_te.shape[1]
    full = geo.max_depth
    source, targets = T.pair_rule(name, preds, y_te)
    pairs = select_pairs(preds, y_te, Xs_te, rng, args.pairs, source, targets)
    margin_of = lambda ci, cj: (lambda Z: model.predict_proba(np.asarray(Z, np.float32))[:, col[cj]]  # noqa: E731
                                - model.predict_proba(np.asarray(Z, np.float32))[:, col[ci]])
    col = {c: k for k, c in enumerate(model.classes_)}
    lime_reg = lime_explainer(X_tr, "regression", seed, False)
    lime_cls = lime_explainer(X_tr, "classification", seed, True)
    import shap
    bg = X_tr[rng.choice(len(X_tr), size=min(args.shap_background, len(X_tr)), replace=False)].astype(np.float64)
    if not args.rescore:
        shap_usual = shap.TreeExplainer(model, data=bg, feature_perturbation="interventional")
    dice = build_dice(model, X_tr, y_tr, seed) if not (args.no_dice or args.rescore) else None
    enc_pool = None
    exact = F <= args.max_exact
    predict = lambda Z: model.predict(np.asarray(Z, np.float32))  # noqa: E731
    areas, excess, cut_pos, first_top, hits = {}, {}, {}, [], {}
    depths = list(range(1, full + 1)) if kind == "árvore" else [full]
    for i, j in pairs:
        xi, xj = X_te[i].astype(np.float64), X_te[j].astype(np.float64)
        ci, cj = preds[i], preds[j]
        scores = method_scores(geo, xi, xj, depths, shift=args.shift)
        if args.rescore:  # as referencias ja gravadas: so ocupam o lugar, para o gerador andar igual
            zero = np.zeros(F)
            ranked = {"método": scores[full], "SHAP contrastivo": zero, "LIME contrastivo": zero, "SHAP usual": zero,
                      "LIME usual": zero, "|Δx|": zero, "aleatória": random_differing(xi, xj, rng),
                      "piso": method_scores(geo_u, xi, xj, [geo_u.max_depth], shift=args.shift)[geo_u.max_depth]}
        else:
            ranked = {"método": scores[full],
                      "SHAP contrastivo": T.treeshap_contrastive(model, xi, xj, ci, cj),
                      "LIME contrastivo": lime_contrastive(lime_reg, margin_of(ci, cj), xi, xj, args.lime_samples),
                      "SHAP usual": T.treeshap_usual(shap_usual, xi, ci, model.classes_),
                      "LIME usual": lime_usual(lime_cls, lambda Z: model.predict_proba(np.asarray(Z, np.float32)), xi,
                                               col[ci], args.lime_samples),
                      "|Δx|": np.abs(xj - xi) / geo.scale, "aleatória": random_differing(xi, xj, rng),
                      "piso": method_scores(geo_u, xi, xj, [geo_u.max_depth], shift=args.shift)[geo_u.max_depth]}
        if kind == "árvore":
            no_path = method_scores(geo, xi, xj, depths, ("folga", "classes"), args.shift)
            ranked["método sem caminho"] = no_path[full]
        if dice is not None:
            ranked["DiCE"] = dice_scores(dice_counterfactuals(dice, xi, cj, args.dice_cfs), xi, xj)
        elif args.rescore and args.had_dice:
            ranked["DiCE"] = np.zeros(F)
        differ = np.abs(xj - xi) > 1e-9
        for key in ("SHAP usual", "LIME usual"):  # as formas usuais tambem so ordenam o que difere
            ranked[key] = np.where(differ, ranked[key], -np.inf)
        orders = {k: order_of(v, rng) for k, v in ranked.items()}
        for k, o in orders.items():
            areas.setdefault(k, []).append(area(swap_curve(predict, xi, xj, cj, o)))
            if name == "synthetic":
                hits.setdefault(k, []).append(precision_at(o, INFORMATIVE))
        if exact:
            if enc_pool is None:
                enc_pool = {c: (np.flatnonzero(preds == c), geo.encode(X_te[preds == c], full)) for c in np.unique(preds)}
            idx, enc = enc_pool[cj]
            d = geo.joint_distance(geo.cos_from(geo.encode(xi[None], full), enc), args.shift)[0]
            mu = X_te[idx[np.argsort(d)[: args.k_target]]].mean(0)
            k_min = minimal_flip(predict, xi, mu, cj, range(F))
            if k_min is not None:
                for k, o in orders.items():
                    curve = swap_curve(predict, xi, mu, cj, o)
                    hit = np.flatnonzero(curve > 0.5)
                    excess.setdefault(k, []).append(float(hit[0] - k_min) if len(hit) else float("nan"))
        if kind == "árvore":
            node = T.split_node(model, xi, xj)
            if node is not None:
                f_cut = int(model.tree_.feature[node])
                for k, o in orders.items():
                    cut_pos.setdefault(k, []).append(int(np.flatnonzero(o == f_cut)[0]))
                cut_depth = int(geo.trees[0].depth[node]) + 1  # o no testa f; os caminhos diferem a partir do filho
                top = next((ell for ell in depths if scores[ell][f_cut] > 1e-12 and scores[ell][f_cut] >= scores[ell].max()),
                           None)
                first_top.append({"cut_depth": cut_depth, "first_top": top})
    mean = lambda d: {k: float(np.nanmean(v)) if len(v) else float("nan") for k, v in d.items()}  # noqa: E731
    out = {"n_pairs": len(pairs), "area": mean(areas), "excess": mean(excess), "cut_position": mean(cut_pos),
           "precision": mean(hits)}
    if first_top:
        out["cut_first"] = float(np.mean([p["first_top"] is not None and p["first_top"] == p["cut_depth"]
                                          for p in first_top]))
        out["cut_first_by"] = float(np.mean([p["first_top"] is not None and p["first_top"] <= p["cut_depth"]
                                             for p in first_top]))
    return out


METHOD_KEYS = ("método", "método sem caminho", "piso")


def rescore(name: str, seed: int, args, out: Path) -> dict:
    """Troca, na execucao gravada, so o que depende do ranking do metodo (o piso inclusive). P1 e P6 nao mudam."""
    import json
    import time
    path = out / "runs" / f"{name}_s{seed}.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    t0 = time.time()
    X, y = load_tabular(name)
    tr, va, te = split(y, seed)
    X_tr, X_va, X_te = X[tr].astype(np.float64), X[va].astype(np.float64), X[te].astype(np.float64)
    _, _, Xs_te = standardize(X[tr], X[va], X[te])
    scale = np.maximum(X_tr.std(0), 1e-6)
    for kind, r in result["models"].items():
        model, floor, _ = T.fit(kind, X_tr, y[tr], X_va, y[va], seed)
        geo, geo_u = T.Geometry(model, scale), T.Geometry(floor, scale)
        preds = model.predict(X_te)
        args.had_dice = "DiCE" in r["p5"]["area"]
        new = p5(name, kind, model, floor, geo, geo_u, X_tr, y[tr], X_te, Xs_te, y[te], preds, seed, args,
                 feature_names(name))
        old = r["p5"]
        assert new["n_pairs"] == old["n_pairs"]
        for metric in ("area", "excess", "cut_position", "precision"):
            for k in METHOD_KEYS:
                if k in new[metric]:
                    old[metric][k] = new[metric][k]
        for k in ("cut_first", "cut_first_by"):
            if k in new:
                old[k] = new[k]
        _compare(result["compare"], kind, r)
    S.save_json(path, result)
    print(f"{name:14s} semente {seed}: " + " ".join(f"{k} área método {v['p5']['area']['método']:.3f}"
                                                   for k, v in result["models"].items()) + f" ({time.time() - t0:.0f}s)",
          flush=True)
    return result


def run_one(name: str, seed: int, args) -> dict:
    X, y = load_tabular(name)
    tr, va, te = split(y, seed)
    X_tr, X_va, X_te = X[tr].astype(np.float64), X[va].astype(np.float64), X[te].astype(np.float64)
    _, _, Xs_te = standardize(X[tr], X[va], X[te])
    scale = np.maximum(X_tr.std(0), 1e-6)
    features = feature_names(name)
    result = {"dataset": name, "seed": seed, "n_features": int(X.shape[1]), "models": {}, "compare": {}}
    for kind in args.models:
        model, floor, leaf = T.fit(kind, X_tr, y[tr], X_va, y[va], seed)
        geo, geo_u = T.Geometry(model, scale), T.Geometry(floor, scale)
        preds, probs = model.predict(X_te), model.predict_proba(X_te)
        r = {"min_leaf": leaf, "depth": geo.max_depth, "test_acc": float((preds == y[te]).mean()),
             "floor_acc": float((floor.predict(X_te) == y[te]).mean())}
        r |= p1_and_p6(model, floor, geo, geo_u, X_te, Xs_te, y[te], preds, probs, seed, args)
        r["p5"] = p5(name, kind, model, floor, geo, geo_u, X_tr, y[tr], X_te, Xs_te, y[te], preds, seed, args, features)
        result["models"][kind] = r
        _compare(result["compare"], kind, r)
    result["test_acc"] = result["models"][args.models[0]]["test_acc"]
    return result


def _compare(compare: dict, kind: str, r: dict) -> None:
    """Os blocos lidos por `stats.py` (afirmacao "<medida>: método > outro"; o Holm junta os modelos)."""
    for b in r["blocks"]:
        m = r["metrics"][b]
        for reading, extra in (("knn_pred", ("proximidade", "entrada")), ("correctness_auc", ("proximidade", "votos"))):
            vals = {"método": m["joint"][reading], "piso": r["floor"][b][reading],
                    **{f"só {s}": m[s][reading] for s in T.SOURCES},
                    **{e: r["baselines"][e][reading] for e in extra}}
            compare[f"{kind} ℓ{list(r['blocks']).index(b) + 1}/{reading}"] = {"ours": "método", "higher": True,
                                                                              "values": vals}
        compare[f"{kind} ℓ{list(r['blocks']).index(b) + 1}/confusion_soft"] = {
            "ours": "método", "higher": True,
            "values": {"método": m["joint"]["confusion_soft"], "piso": r["floor"][b]["confusion_soft"]}}
    p = r["p5"]
    for metric, key, higher in (("área de trocas", "area", True), ("trocas além do mínimo", "excess", False),
                                ("posição do corte", "cut_position", False), ("precisão@4", "precision", True)):
        vals = {k: v for k, v in p[key].items() if np.isfinite(v)}
        if "método" in vals and len(vals) > 1:
            compare[f"{kind}/{metric}"] = {"ours": "método", "higher": higher, "values": vals}
    compare[f"{kind}/datação"] = {"ours": "método", "higher": True,
                                  "values": {"método": r["dating"]["detrended"], "zero": 0.0}}


def write_report(runs: list[dict], args, out: Path) -> None:
    names = list(dict.fromkeys(r["dataset"] for r in runs))

    def pm(v, d=3):
        v = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=float)
        return f"{v.mean():.{d}f} ± {v.std():.{d}f}".replace(".", ",") if len(v) else "—"

    L = ["# Estudo de caso — árvore de decisão e floresta aleatória\n",
         "Média ± desvio entre sementes por base. Testes em `python stats.py`.\n"]
    for kind in args.models:
        L += [f"## {kind}\n", "| base | acurácia | piso | profundidade | datação (bruta) | datação (sem tendência) | "
              "corte em 1º na profundidade da separação |", "|---|---|---|---|---|---|---|"]
        for n in names:
            rs = [r["models"][kind] for r in runs if r["dataset"] == n]
            L.append(f"| {n} | {pm([r['test_acc'] for r in rs])} | {pm([r['floor_acc'] for r in rs])} | "
                     f"{pm([r['depth'] for r in rs], 1)} | {pm([r['dating']['raw'] for r in rs], 2)} | "
                     f"{pm([r['dating']['detrended'] for r in rs], 2)} | {pm([r['p5'].get('cut_first') for r in rs], 2)} |")
        L.append("")
        keys = list(dict.fromkeys(k for r in runs for k in r["models"][kind]["p5"]["area"]))
        for metric, key in (("Área de trocas em direção a j", "area"), ("Trocas além do mínimo exato (F ≤ 24)", "excess"),
                            ("Posição do atributo de separação (0 = primeiro)", "cut_position"),
                            ("Precisão@4 (dados sintéticos)", "precision")):
            if not any(r["models"][kind]["p5"][key] for r in runs):
                continue
            L += [f"### {metric}\n", "| base | " + " | ".join(k.replace("|", "\\|") for k in keys) + " |",
                  "|---|" + "---|" * len(keys)]
            for n in names:
                rs = [r["models"][kind]["p5"][key] for r in runs if r["dataset"] == n]
                if any(rs):
                    L.append(f"| {n} | " + " | ".join(pm([x.get(k, np.nan) for x in rs]) for k in keys) + " |")
            L.append("")
    (out / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=[*DATASETS, "heloc"])
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--pairs", type=int, default=100)
    ap.add_argument("--k-target", type=int, default=5)
    ap.add_argument("--max-exact", type=int, default=24, help="F maximo para o contrafactual minimo exato")
    ap.add_argument("--lime-samples", type=int, default=2000)
    ap.add_argument("--shap-background", type=int, default=100)
    ap.add_argument("--dice-cfs", type=int, default=5)
    ap.add_argument("--no-dice", action="store_true")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--shift", type=float, default=1.0)
    ap.add_argument("--min-errors", type=int, default=10)
    ap.add_argument("--out", default="outputs/tree_case")
    ap.add_argument("--rescore", action="store_true",
                    help="refaz so o que depende do ranking do metodo nas execucoes gravadas")
    args = ap.parse_args()
    args.had_dice = False

    out = Path(args.out)
    keys = [(n, s) for n in args.datasets for s in range(args.seeds)]
    describe = lambda r: " ".join(f"{k}: acc {v['test_acc']:.3f}, área método {v['p5']['area'].get('método', np.nan):.3f} "  # noqa: E731
                                  f"SHAP {v['p5']['area'].get('SHAP contrastivo', np.nan):.3f}" for k, v in r["models"].items()) + " "
    if args.rescore:
        runs = [rescore(n, s, args, out) for n, s in keys]
    else:
        runs = S.run_all(keys, lambda n, s: run_one(n, s, args), out, describe)
    write_report(runs, args, out)
    print(f"pronto: {out}/")


if __name__ == "__main__":
    main()
