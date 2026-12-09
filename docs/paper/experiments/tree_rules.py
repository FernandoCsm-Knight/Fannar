"""Estudo de caso: as regras da arvore de decisao do HELOC recuperadas pela geometria.

Mesma arvore, mesmos pares e mesmo ranking de `tree_case_study.py` (i corretamente Bad, j o cliente Good
mais proximo; ranking pela Gram conjunta na ultima profundidade). Cada par se separa num no da arvore;
o no e acertado quando o atributo que o metodo poe em 1o lugar e o atributo do no. Para cada no, a regra
recuperada e o atributo e o intervalo em que o limiar precisa estar para separar os pares acertados,
[max min(x_i,f, x_j,f), min max(x_i,f, x_j,f)] sobre esses pares. As mesmas contagens sao feitas para o
metodo sem a fonte de caminho (que codifica o no), o SHAP contrastivo (teto), |Δx|, a ordem aleatoria e o
piso (arvore com rotulos embaralhados).

Uso:
    python tree_rules.py                         # HELOC, 3 sementes, 150 pares; tabela da semente 0
    python tree_rules.py --seeds 1 --pairs 50
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src import trees as T
from src.data_tabular import feature_names, load_tabular, split, standardize
from src.pairs import order_of, random_differing, select_pairs
from tree_case_study import method_scores

RANKINGS = ("método", "método sem caminho", "SHAP contrastivo", "|Δx|", "aleatória", "piso")

# nomes em portugues dos atributos do HELOC (FICO, 2018) que aparecem nas tabelas
PT = {"ExternalRiskEstimate": "Escore de risco externo", "MSinceOldestTradeOpen": "Meses desde a conta mais antiga",
      "MSinceMostRecentTradeOpen": "Meses desde a conta mais recente", "AverageMInFile": "Idade média das contas (meses)",
      "NumSatisfactoryTrades": "Contas em dia", "NumTrades60Ever2DerogPubRec": "Contas com atraso de 60 dias",
      "NumTrades90Ever2DerogPubRec": "Contas com atraso de 90 dias", "PercentTradesNeverDelq": "Contas nunca em atraso (\\%)",
      "MSinceMostRecentDelq": "Meses desde o último atraso", "MaxDelq2PublicRecLast12M": "Pior atraso em 12 meses",
      "MaxDelqEver": "Pior atraso", "NumTotalTrades": "Total de contas", "NumTradesOpeninLast12M": "Contas abertas em 12 meses",
      "PercentInstallTrades": "Contas de parcelamento (\\%)", "MSinceMostRecentInqexcl7days": "Meses desde a última consulta",
      "NumInqLast6M": "Consultas em 6 meses", "NumInqLast6Mexcl7days": "Consultas em 6 meses (sem 7 dias)",
      "NetFractionRevolvingBurden": "Uso do crédito rotativo (\\%)", "NetFractionInstallBurden": "Uso do parcelamento (\\%)",
      "NumRevolvingTradesWBalance": "Contas rotativas com saldo", "NumInstallTradesWBalance": "Parcelamentos com saldo",
      "NumBank2NatlTradesWHighUtilization": "Contas com uso alto", "PercentTradesWBalance": "Contas com saldo (\\%)"}


def run_one(seed: int, args) -> dict:
    name = "heloc"
    X, y = load_tabular(name)
    tr, va, te = split(y, seed)
    X_tr, X_va, X_te = X[tr].astype(np.float64), X[va].astype(np.float64), X[te].astype(np.float64)
    _, _, Xs_te = standardize(X[tr], X[va], X[te])
    scale = np.maximum(X_tr.std(0), 1e-6)
    model, floor, leaf = T.fit("árvore", X_tr, y[tr], X_va, y[va], seed)
    geo, geo_u = T.Geometry(model, scale), T.Geometry(floor, scale)
    preds = model.predict(X_te)
    rng = np.random.default_rng(seed)
    source, targets = T.pair_rule(name, preds, y[te])
    pairs = select_pairs(preds, y[te], Xs_te, rng, args.pairs, source, targets)
    full = geo.max_depth
    t = model.tree_
    records = []
    for i, j in pairs:
        xi, xj = X_te[i], X_te[j]
        node = T.split_node(model, xi, xj)
        if node is None:
            continue
        ranked = {"método": method_scores(geo, xi, xj, [full], shift=args.shift)[full],
                  "método sem caminho": method_scores(geo, xi, xj, [full], ("folga", "classes"), args.shift)[full],
                  "SHAP contrastivo": T.treeshap_contrastive(model, xi, xj, preds[i], preds[j]),
                  "|Δx|": np.abs(xj - xi) / scale, "aleatória": random_differing(xi, xj, rng),
                  "piso": method_scores(geo_u, xi, xj, [geo_u.max_depth], shift=args.shift)[geo_u.max_depth]}
        records.append({"node": int(node), "feature": int(t.feature[node]), "threshold": float(t.threshold[node]),
                        "depth": int(geo.trees[0].depth[node]), "xi": xi.tolist(), "xj": xj.tolist(),
                        "top": {k: int(order_of(v, rng)[0]) for k, v in ranked.items()}})
    return {"seed": seed, "min_leaf": leaf, "test_acc": float((preds == y[te]).mean()), "n_test": int(len(te)),
            "leaves": int(model.get_n_leaves()), "depth": int(model.get_depth()), "n_pairs": len(pairs),
            "records": records}


def node_table(run: dict, features: list[str], ranking: str = "método") -> list[dict]:
    """Uma linha por no de separacao, na ordem em pre-ordem (raiz primeiro)."""
    by = defaultdict(list)
    for r in run["records"]:
        by[r["node"]].append(r)
    rows = []
    for node in sorted(by):
        rs = by[node]
        f = rs[0]["feature"]
        hit = [r for r in rs if r["top"][ranking] == f]
        lo = max((min(r["xi"][f], r["xj"][f]) for r in hit), default=np.nan)
        hi = min((max(r["xi"][f], r["xj"][f]) for r in hit), default=np.nan)
        wrong = defaultdict(int)
        for r in rs:
            if r["top"][ranking] != f:
                wrong[features[r["top"][ranking]]] += 1
        rows.append({"node": node, "depth": rs[0]["depth"], "feature": features[f], "threshold": rs[0]["threshold"],
                     "pairs": len(rs), "hits": len(hit), "lo": lo, "hi": hi, "wrong": dict(wrong)})
    return rows


def _num(v: float) -> str:
    return (f"{v:.0f}" if abs(v - round(v)) < 1e-9 else f"{v:.1f}").replace(".", ",").replace("-", "$-$")


def write_report(runs: list[dict], features: list[str], out: Path) -> None:
    r0 = runs[0]
    rows = node_table(r0, features)
    L = ["# Regras da árvore do HELOC recuperadas pela geometria\n",
         f"Semente {r0['seed']}: árvore com {r0['leaves']} folhas e profundidade {r0['depth']} (folha mínima "
         f"{r0['min_leaf']}), acerto {r0['test_acc']:.3f} em {r0['n_test']} clientes de teste; "
         f"{len(r0['records'])} de {r0['n_pairs']} pares se separam num nó.\n",
         "| nó | prof. | atributo | regra da árvore | regra recuperada | pares | acertados | erros |",
         "|---|---|---|---|---|---|---|---|"]
    for k, r in enumerate(rows, 1):
        rec = f"corte entre {_num(r['lo'])} e {_num(r['hi'])}" if r["hits"] else "—"
        L.append(f"| {k} | {r['depth']} | {r['feature']} | ≤ {r['threshold']:.1f} | {rec} | {r['pairs']} | "
                 f"{r['hits']} | {', '.join(f'{f} ({c})' for f, c in r['wrong'].items()) or '—'} |")
    L += ["", "## Pares cujo atributo de separação é o 1º do ranking\n",
          "| ranking | " + " | ".join(f"semente {r['seed']}" for r in runs) + " | média | nós com todos os pares |",
          "|---|" + "---|" * (len(runs) + 2)]
    for key in RANKINGS:
        fr = [np.mean([x["top"][key] == x["feature"] for x in r["records"]]) for r in runs]
        full = [np.mean([t["hits"] == t["pairs"] for t in node_table(r, features, key)]) for r in runs]
        L.append(f"| {key.replace('|', chr(92) + '|')} | " + " | ".join(f"{v:.3f}" for v in fr) +
                 f" | {np.mean(fr):.3f} | {np.mean(full):.3f} |")
    (out / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # tabela LaTeX da semente 0 (booktabs)
    T_ = ["\\begin{tabular}{rlrlrr}", "\\toprule",
          "Nó & Atributo & Regra da árvore & Regra recuperada & Pares & Acertados \\\\", "\\midrule"]
    for k, r in enumerate(rows, 1):
        rec = f"corte entre {_num(r['lo'])} e {_num(r['hi'])}" if r["hits"] else "---"
        hits = f"\\textbf{{{r['hits']}}}" if r["hits"] == r["pairs"] else str(r["hits"])
        T_.append(f"{k} & {PT.get(r['feature'], r['feature'])} & $\\leq {_num(r['threshold'])}$ & {rec} & "
                  f"{r['pairs']} & {hits} \\\\")
    tot_p, tot_h = sum(r["pairs"] for r in rows), sum(r["hits"] for r in rows)
    T_ += ["\\midrule", f"\\multicolumn{{4}}{{l}}{{Total}} & {tot_p} & {tot_h} \\\\", "\\bottomrule", "\\end{tabular}"]
    (out / "tabela_regras.tex").write_text("\n".join(T_) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--pairs", type=int, default=150)
    ap.add_argument("--shift", type=float, default=1.0)
    ap.add_argument("--out", default="outputs/tree_rules")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    runs = []
    for s in range(args.seeds):
        path = out / "runs" / f"heloc_s{s}.json"
        if path.exists():
            runs.append(json.loads(path.read_text(encoding="utf-8")))
            continue
        r = run_one(s, args)
        path.write_text(json.dumps(r), encoding="utf-8")
        runs.append(r)
        print(f"semente {s}: {r['leaves']} folhas, acerto {r['test_acc']:.3f}, "
              f"método {np.mean([x['top']['método'] == x['feature'] for x in r['records']]):.3f}", flush=True)
    write_report(runs, feature_names("heloc"), out)
    print(f"pronto: {out}/")


if __name__ == "__main__":
    main()
