"""P5 no MLP: por que esta amostra foi classificada de forma diferente daquela? (leitura de pares)

Para cada amostra i do teste classificada corretamente, j e a amostra mais proxima de i nos atributos
padronizados entre as que o modelo classifica de outra forma. Cada atributo f recebe

    w(a, b; f) = k(a^(f←b), b) − k(a^(f←b), a) − k(a, b) + 1,   w_f = [w(x_i, x_j; f) + w(x_j, x_i; f)] / 2

no kernel conjunto de cada bloco (alvo fixo), com a^(f←b) = a com o atributo f levado ao valor de b: 2F + 2
avaliacoes do modelo. Teste de trocas: levam-se os k primeiros atributos de cada ranking ao valor de j
e mede-se se a predicao de i passa a ser a de j; a area sob a curva (sobre k/F) e maior quando o ranking
poe primeiro o que decide. Rankings comparados:

  metodo       w_f no kernel conjunto, em cada bloco
  |Δx|         a maior diferenca padronizada
  ∇f·Δx        ∂(f_{c_j} − f_{c_i})/∂x_i · (x_j − x_i)
  IG           gradientes integrados da mesma margem no caminho reto de x_i a x_j: o teto do teste
  SHAP contrastivo / usual, LIME contrastivo / usual, DiCE
               as mesmas referencias do estudo de caso das arvores (`tree_case_study.py`), com o SHAP
               pelo KernelSHAP: a forma contrastiva explica p_{c_j} − p_{c_i} com x_j de fundo; a usual,
               a classe de i com um resumo do treino de fundo
  aleatória    ordem aleatoria entre os atributos que diferem
  piso         o mesmo w_f no MLP nao treinado

Nos dados sinteticos (`--datasets synthetic`), em que so os quatro primeiros atributos geram as classes,
mede-se tambem a precisao@4 de cada ranking (acaso 4/16).

Uso:
    python tabular_differences.py
    python tabular_differences.py --datasets synthetic --out outputs/synthetic_pairs
    python tabular_differences.py --rescore     # refaz so o metodo e o piso nas execucoes gravadas
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from src import suite as S
from src.attributions import (DICE_TIMEOUTS, TorchClassifier, build_dice, dice_counterfactuals, dice_scores, gradxdelta,
                              integrated_gradients, kernelshap_contrastive, kernelshap_usual, lime_contrastive,
                              lime_explainer, lime_usual)
from src.data_tabular import DATASETS, INFORMATIVE, class_names, feature_names
from src.pairs import area, order_of, pair_scores, precision_at, random_differing, select_pairs, swap_curve
from src.tabular import add_recipe_args, joint_distances, predict_fn, prepare

REFERENCES = ("|Δx|", "∇f·Δx", "IG", "SHAP contrastivo", "SHAP usual", "LIME contrastivo", "LIME usual", "DiCE",
              "aleatória")


def method_scores(model, xi, xj, device, target, shift) -> dict:
    """{bloco: w_f}: quanto trocar o atributo f aproxima cada objeto do outro no kernel conjunto."""
    kern = lambda X, R: {b: 1.0 - 0.5 * d ** 2 for b, d in joint_distances(model, X, R, device, target, shift).items()}  # noqa: E731
    return pair_scores(kern, xi, xj)


def run_one(name: str, seed: int, args, device) -> dict:
    d = prepare(name, seed, args, device)
    predict = predict_fn(d.model, device)
    preds = predict(d.X_te)
    rng = np.random.default_rng(seed)
    blocks = d.model.block_names
    synthetic = name == "synthetic"
    if not args.rescore:
        import shap
        clf = TorchClassifier(d.model, device)
        proba = clf.predict_proba
        lime_reg = lime_explainer(d.X_tr, "regression", seed, False)
        lime_cls = lime_explainer(d.X_tr, "classification", seed, True)
        bg = shap.kmeans(d.X_tr, args.shap_background)
        shap_usual = shap.KernelExplainer(proba, bg)
        DICE_TIMEOUTS[0] = 0
        dice = build_dice(clf, d.X_tr, d.y_tr, seed)
    ns = lambda F: args.shap_samples or 2 * F + 2048  # noqa: E731
    xrng = np.random.default_rng([seed, 1])  # as referencias novas nao mexem no gerador das demais
    areas, hits, examples = {}, {}, []
    for i, j in select_pairs(preds, d.y_te, d.X_te, rng, args.pairs):
        xi, xj, ci, cj = d.X_te[i].astype(np.float64), d.X_te[j].astype(np.float64), int(preds[i]), int(preds[j])
        scores = method_scores(d.model, xi, xj, device, args.fixed_target, args.shift)
        floor = method_scores(d.untrained, xi, xj, device, args.fixed_target, args.shift)
        ranked = {"|Δx|": np.abs(xj - xi), "∇f·Δx": gradxdelta(d.model, xi, xj, ci, cj, device),
                  "IG": integrated_gradients(d.model, xi, xj, ci, cj, device, args.ig_steps),
                  "aleatória": random_differing(xi, xj, rng)}
        F = len(xi)
        differ = np.abs(xj - xi) > 1e-9
        margin = lambda Z, ci=ci, cj=cj: (lambda P: P[:, cj] - P[:, ci])(proba(Z))  # noqa: E731
        extra = {} if args.rescore else {"SHAP contrastivo": kernelshap_contrastive(proba, xi, xj, ci, cj, ns(F)),
                 "SHAP usual": np.where(differ, kernelshap_usual(shap_usual, xi, ci, ns(F)), -np.inf),
                 "LIME contrastivo": lime_contrastive(lime_reg, margin, xi, xj, args.lime_samples),
                 "LIME usual": np.where(differ, lime_usual(lime_cls, proba, xi, ci, args.lime_samples), -np.inf),
                 "DiCE": dice_scores(dice_counterfactuals(dice, xi, cj, args.dice_cfs, timeout=args.dice_timeout), xi, xj)}
        for key, score in extra.items():
            order = order_of(score, xrng)
            areas.setdefault(key, []).append(area(swap_curve(predict, xi, xj, cj, order)))
            if synthetic:
                hits.setdefault(key, []).append(precision_at(order, INFORMATIVE))
        ranked |= {f"método@{b}": scores[b] for b in blocks} | {f"piso@{b}": floor[b] for b in blocks}
        for key, score in ranked.items():
            order = order_of(score, rng)
            areas.setdefault(key, []).append(area(swap_curve(predict, xi, xj, cj, order)))
            if synthetic:
                hits.setdefault(key, []).append(precision_at(order, INFORMATIVE))
        if len(examples) < args.examples:
            eb = scores[args.example_block]
            top = order_of(eb, rng)[: args.top]
            examples.append({"i": i, "j": j, "true_i": int(d.y_te[i]), "pred_i": ci, "pred_j": cj,
                             "top": [{"feature": int(f), "delta": float(eb[f]), "value_i": float(xi[f]),
                                      "value_j": float(xj[f])} for f in top]})
    mean = {k: float(np.mean(v)) for k, v in areas.items()}
    if args.rescore:
        return {"area": mean, "precision": {k: float(np.mean(v)) for k, v in hits.items()}, "examples": examples}
    compare = {}
    for b in blocks:
        compare[f"MLP {b}/área de trocas"] = {"ours": "método", "higher": True, "values":
                                              {"método": mean[f"método@{b}"], "piso": mean[f"piso@{b}"],
                                               **{r: mean[r] for r in REFERENCES}}}
        if synthetic:
            compare[f"MLP {b}/precisão@4"] = {"ours": "método", "higher": True, "values":
                                             {"método": float(np.mean(hits[f"método@{b}"])),
                                              "piso": float(np.mean(hits[f"piso@{b}"])),
                                              **{r: float(np.mean(hits[r])) for r in REFERENCES}}}
    return {"dice_timeouts": DICE_TIMEOUTS[0], "dataset": name, "seed": seed, "n_features": int(d.X_te.shape[1]), "blocks": blocks,
            "test_acc": float((preds == d.y_te).mean()), "n_pairs": len(areas["IG"]), "area": mean,
            "ceiling_fraction": {b: mean[f"método@{b}"] / max(mean["IG"], 1e-12) for b in blocks},
            "precision": {k: float(np.mean(v)) for k, v in hits.items()}, "examples": examples, "compare": compare}


def rescore(name: str, seed: int, args, device, out: Path) -> dict:
    """Troca, na execucao gravada, so o que depende da pontuacao do metodo (o piso inclusive)."""
    import json
    import time
    path = out / "runs" / f"{name}_s{seed}.json"
    r = json.loads(path.read_text(encoding="utf-8"))
    t0 = time.time()
    new = run_one(name, seed, args, device)
    ours = lambda k: k.startswith("método@") or k.startswith("piso@")  # noqa: E731
    for k, v in new["area"].items():
        if ours(k):
            r["area"][k] = v
    for k, v in new["precision"].items():
        if ours(k):
            r["precision"][k] = v
    r["examples"] = new["examples"]
    r["ceiling_fraction"] = {b: r["area"][f"método@{b}"] / max(r["area"]["IG"], 1e-12) for b in r["blocks"]}
    for key, c in r["compare"].items():
        b = key.split()[1].split("/")[0]
        metric = "area" if key.endswith("área de trocas") else "precision"
        c["values"]["método"] = r[metric][f"método@{b}"]
        c["values"]["piso"] = r[metric][f"piso@{b}"]
    S.save_json(path, r)
    eb = args.example_block
    print(f"{name:14s} semente {seed}: área método@{eb} {r['area'][f'método@{eb}']:.3f} IG {r['area']['IG']:.3f} "
          f"({time.time() - t0:.0f}s)", flush=True)
    return r


def write_report(runs: list[dict], args, out: Path) -> None:
    names = list(dict.fromkeys(r["dataset"] for r in runs))
    blocks = runs[0]["blocks"]
    eb = args.example_block
    keys = [k for k in (f"método@{eb}", *REFERENCES, f"piso@{eb}") if all(k in r["area"] for r in runs)]

    def pm(values):
        v = np.asarray(values, dtype=float)
        return f"{v.mean():.3f} ± {v.std():.3f}".replace(".", ",")

    L = ["# P5 no MLP — leitura de pares\n",
         f"Área sob a curva de trocas (maior = o ranking põe primeiro o que decide); {args.pairs} pares por "
         "execução, média ± desvio entre sementes. O IG é o teto do teste.\n",
         "| base | " + " | ".join(k.replace("|", "\\|") for k in keys) + " | fração do teto |",
         "|---|" + "---|" * (len(keys) + 1)]
    for n in names:
        rs = [r for r in runs if r["dataset"] == n]
        L.append(f"| {n} | " + " | ".join(pm([r["area"][k] for r in rs]) for k in keys)
                 + f" | {pm([r['ceiling_fraction'][eb] for r in rs])} |")
    L += ["", "## O método bloco a bloco: fração do teto (IG), média entre bases\n",
          "| | " + " | ".join(blocks) + " |", "|---|" + "---|" * len(blocks),
          "| fração do teto | " + " | ".join(pm([np.mean([r["ceiling_fraction"][b] for r in runs if r["dataset"] == n])
                                                for n in names]) for b in blocks) + " |"]
    if runs[0]["precision"]:
        L += ["", "## Precisão@4 dos atributos informativos (acaso 0,25)\n", "| ranking | precisão@4 |", "|---|---|"]
        for k in runs[0]["precision"]:
            L.append(f"| {k.replace('|', chr(92) + '|')} | {pm([r['precision'][k] for r in runs])} |")
    L += ["", "Testes: `python stats.py`.\n"]
    (out / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    expl = ["# Exemplos de explicação\n",
            f"Para cada par, os {args.top} atributos cuja troca mais aproxima i de j na Gram conjunta de {eb}.\n"]
    for n in names:
        r = next(r for r in runs if r["dataset"] == n)
        feats, classes = feature_names(n), class_names(n)
        expl.append(f"## {n}\n")
        for p in r["examples"]:
            expl += [f"**i**: classe {classes[p['true_i']]}, predita {classes[p['pred_i']]} · **j**: predita "
                     f"{classes[p['pred_j']]}\n", "| atributo | valor em i | valor em j | w_f |", "|---|---|---|---|"]
            expl += [f"| {feats[t['feature']]} | {t['value_i']:+.2f} | {t['value_j']:+.2f} | {t['delta']:+.4f} |"
                     for t in p["top"]] + [""]
    (out / "explanations.md").write_text("\n".join(expl) + "\n", encoding="utf-8")


def main() -> None:
    from tabular_suite import add_reading_args
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--pairs", type=int, default=100)
    ap.add_argument("--ig-steps", type=int, default=64)
    ap.add_argument("--lime-samples", type=int, default=2000)
    ap.add_argument("--shap-background", type=int, default=20, help="centroides do k-means do treino (SHAP usual)")
    ap.add_argument("--shap-samples", type=int, default=0, help="avaliacoes do KernelSHAP; 0 = 2F + 2048")
    ap.add_argument("--dice-cfs", type=int, default=5)
    ap.add_argument("--dice-timeout", type=float, default=60, help="segundos por consulta do DiCE; acima, conta como nao encontrado")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--examples", type=int, default=3, help="pares explicados por execucao")
    ap.add_argument("--example-block", default="b6")
    add_recipe_args(ap)
    add_reading_args(ap)
    ap.add_argument("--out", default="outputs/tabular_differences")
    ap.add_argument("--rescore", action="store_true",
                    help="refaz so o metodo e o piso nas execucoes gravadas (as referencias e os pares nao mudam)")
    args = ap.parse_args()

    out = Path(args.out)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    keys = [(n, s) for n in args.datasets for s in range(args.seeds)]
    describe = lambda r: (f"área método@{args.example_block} {r['area'][f'método@{args.example_block}']:.3f} "  # noqa: E731
                          f"IG {r['area']['IG']:.3f} |Δx| {r['area']['|Δx|']:.3f} ")
    if args.rescore:
        runs = [rescore(n, s, args, device, out) for n, s in keys]
    else:
        runs = S.run_all(keys, lambda n, s: run_one(n, s, args, device), out, describe)
    write_report(runs, args, out)
    print(f"pronto: {out}/")


if __name__ == "__main__":
    main()
