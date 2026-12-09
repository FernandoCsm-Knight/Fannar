"""P5 no MLP: o que precisaria mudar em i para que o modelo o classificasse como j? (Algoritmo `alg:contrafactual`)

Pares como em `tabular_differences.py`. O alvo e a media μ dos k = 5 objetos do teste preditos na classe
de j mais proximos de i na Gram conjunta do bloco. Em cada passo, o atributo escolhido e o de maior ganho
pela derivada do kernel na representacao (`src/pairs.representation_gain`): o gradiente da similaridade
media de u(x) ao centroide de c_j (os objetos da amostra da Gram preditos c_j), projetado no deslocamento
da representacao ao levar o atributo a μ_f; o atributo anda de x_f a μ_f nas fracoes 1/4, 1/2, 3/4 e 1
ate a predicao mudar. Variantes (`src/pairs.counterfactual`):

  sequencial   o Algoritmo, recalculando o ganho a cada passo
  sem Ω        o mesmo, com o kernel so de A e W
  fixo         o ganho calculado uma vez, a partir de x_i
  saída        guiado pelo ganho na margem f_{c_j} − f_{c_i} do modelo, como o NICE
  aleatória    ordem aleatoria entre os atributos que diferem de μ

e o DiCE (metodo genetico, como no estudo de caso das arvores), do qual se reportam o contrafactual mais
esparso e a media dos validos.

Medidas (Guidotti, 2022): validade, numero de atributos alterados, distancia L1 padronizada a x_i,
plausibilidade (distancia padronizada ao objeto de treino mais proximo predito na classe alvo), avaliacoes
do modelo e tempo. O bloco e um so (`--block`): no ultimo, Ω sob alvo fixo e constante, e "sem Ω" seria
identico a variante completa.

Uso:
    python mlp_counterfactual.py
    python mlp_counterfactual.py --datasets letter --seeds 1 --pairs 20
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from src import suite as S
from src.data_tabular import DATASETS
from src.attributions import DICE_TIMEOUTS, TorchClassifier, build_dice, dice_counterfactuals
from src.pairs import CountingPredict, cf_metrics, counterfactual, representation_gain, select_pairs, timed
from src.sampling import gram_sample
from src.tabular import add_recipe_args, joint_distances, prepare, predict_fn, representations

VARIANTS = {"sequencial": ("seq", ("params", "activations", "grads")), "sem Ω": ("seq", ("params", "activations")),
            "fixo": ("fixed", ("params", "activations", "grads")), "saída": ("seq", None), "aleatória": ("random", None)}
DICE = ("DiCE (mais esparso)", "DiCE (média)")
METHODS = (*VARIANTS, *DICE)
METRICS = {"validade": ("valid", True), "atributos alterados": ("n_changed", False), "L1": ("l1", False),
           "plausibilidade": ("plausibility", False), "avaliações": ("evaluations", False)}


def run_one(name: str, seed: int, args, device) -> dict:
    d = prepare(name, seed, args, device)
    base_predict = predict_fn(d.model, device)
    preds, preds_tr = base_predict(d.X_te), base_predict(d.X_tr)
    rng = np.random.default_rng(seed)
    scale = np.ones(d.X_te.shape[1])  # os atributos ja estao padronizados pelo treino
    F = d.X_te.shape[1]
    sample = gram_sample(d.y_te, d.n_classes, seed)
    ref_all = {keys: representations(d.model, d.X_te[sample], device, args.block, args.fixed_target, keys)
               for _, keys in VARIANTS.values() if keys is not None}
    DICE_TIMEOUTS[0] = 0
    dice = build_dice(TorchClassifier(d.model, device), d.X_tr, d.y_tr, seed)
    records = []
    for i, j in select_pairs(preds, d.y_te, d.X_te, rng, args.pairs):
        xi, ci, cj = d.X_te[i].astype(np.float64), int(preds[i]), int(preds[j])
        pool = np.flatnonzero(preds == cj)
        dist = joint_distances(d.model, xi[None], d.X_te[pool], device, args.fixed_target, args.shift,
                               [args.block])[args.block][0]
        S_ = d.X_te[pool[np.argsort(dist)[: args.k_target]]].astype(np.float64)
        mu = S_.mean(0)
        target_train = d.X_tr[preds_tr == cj]
        rec = {"i": i, "j": j, "pred_i": ci, "pred_j": cj, "variants": {}}
        in_class = preds[sample] == cj
        if not in_class.any():  # nenhum objeto da amostra predito c_j: o centroide dos k vizinhos
            in_class = None
        for label, (mode, keys) in VARIANTS.items():
            predict = CountingPredict(base_predict)
            evals = [0]
            ref = None
            if keys is not None:
                ref = ({k: v[in_class] for k, v in ref_all[keys].items()} if in_class is not None else
                       representations(d.model, S_, device, args.block, args.fixed_target, keys))

            def gain(x, cand, keys=keys, ref=ref):
                evals[0] += len(cand) + 1
                if keys is None:  # saida (NICE)
                    with torch.no_grad():
                        z = d.model(torch.from_numpy(np.concatenate([x[None], cand]).astype(np.float32)).to(device))
                        m = (z[:, cj] - z[:, ci]).double().cpu().numpy()
                    return m[1:] - m[0]
                u = representations(d.model, np.concatenate([x[None], cand]), device, args.block,
                                    args.fixed_target, keys)
                return representation_gain({k: v[:1] for k, v in u.items()}, {k: v[1:] for k, v in u.items()},
                                           ref, args.shift)

            (x, changed, valid), seconds = timed(counterfactual, predict, xi, mu, cj, range(F), mode, rng, gain)
            rec["variants"][label] = cf_metrics(x, xi, valid, scale, target_train, seconds, predict.calls + evals[0])
        cfs, seconds = timed(dice_counterfactuals, dice, xi, cj, args.dice_cfs, timeout=args.dice_timeout)
        ms = [cf_metrics(c, xi, True, scale, target_train, seconds) for c in cfs if base_predict(c[None])[0] == cj]
        fail = cf_metrics(xi, xi, False, scale, target_train, seconds)
        rec["variants"]["DiCE (mais esparso)"] = min(ms, key=lambda m: (m["n_changed"], m["l1"])) if ms else fail
        rec["variants"]["DiCE (média)"] = ({k: (float(np.mean([m[k] for m in ms])) if k != "valid" else True)
                                            for k in ms[0]} if ms else fail)
        records.append(rec)
    compare = {}
    for metric, (key, higher) in METRICS.items():
        values = {}
        for label in METHODS:
            vs = [r["variants"][label] for r in records]
            vs = vs if key == "valid" else [v for v in vs if v["valid"]]  # as demais medidas: so os validos
            vals = [v[key] for v in vs if key in v]
            values[label] = float(np.mean(vals)) if vals else float("nan")
        compare[f"MLP {args.block}/{metric}"] = {"ours": "sequencial", "higher": higher, "values": values}
    return {"dice_timeouts": DICE_TIMEOUTS[0], "dataset": name, "seed": seed, "block": args.block, "test_acc": float((preds == d.y_te).mean()),
            "n_pairs": len(records), "pairs": records, "compare": compare}


def write_report(runs: list[dict], out: Path) -> None:
    names = list(dict.fromkeys(r["dataset"] for r in runs))
    L = ["# P5 no MLP — construção do contrafactual\n",
         f"Bloco {runs[0]['block']}. Média entre sementes por base (as medidas além da validade, só sobre os "
         "contrafactuais válidos); testes em `python stats.py`.\n"]
    for metric in METRICS:
        L += [f"## {metric}\n", "| base | " + " | ".join(METHODS) + " |", "|---|" + "---|" * len(METHODS)]
        key = f"MLP {runs[0]['block']}/{metric}"
        for n in names:
            rs = [r for r in runs if r["dataset"] == n]
            L.append(f"| {n} | " + " | ".join(f"{np.nanmean([r['compare'][key]['values'][v] for r in rs]):.3f}".replace(".", ",")
                                              for v in METHODS) + " |")
        L.append("")
    (out / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    from tabular_suite import add_reading_args
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--pairs", type=int, default=100)
    ap.add_argument("--block", default="b3")
    ap.add_argument("--k-target", type=int, default=5, help="objetos da classe alvo cuja media e o alvo μ")
    ap.add_argument("--dice-cfs", type=int, default=5)
    ap.add_argument("--dice-timeout", type=float, default=60, help="segundos por consulta do DiCE; acima, conta como nao encontrado")
    add_recipe_args(ap)
    add_reading_args(ap)
    ap.add_argument("--out", default="outputs/mlp_counterfactual")
    args = ap.parse_args()

    out = Path(args.out)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    keys = [(n, s) for n in args.datasets for s in range(args.seeds)]
    describe = lambda r: "validade " + " ".join(  # noqa: E731
        f"{v} {r['compare'][f'MLP {args.block}/validade']['values'][v]:.2f}" for v in VARIANTS) + " "
    runs = S.run_all(keys, lambda n, s: run_one(n, s, args, device), out, describe)
    write_report(runs, out)
    print(f"pronto: {out}/")


if __name__ == "__main__":
    main()
