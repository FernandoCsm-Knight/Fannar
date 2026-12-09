"""Analise estatistica de todos os experimentos (Subsecao `subsec:estatistica`).

Nao treina nada: le os `runs/*.json` ja gravados e escreve `outputs/stats/tables.md` e `stats.json`.

A regra e a mesma em todos os experimentos:

  unidade       a base, cuja medida e a media entre as sementes (e, nas leituras de pares, os pares ja
                vem promediados em cada execucao);
  afirmacao     reportada pela fracao das bases em que se sustenta (comparacao estrita; leituras
                indefinidas excluidas) e por um teste pareado sobre as bases: Wilcoxon bilateral com
                IC bootstrap de 95% da diferenca media, quando duas representacoes ou tecnicas sao
                comparadas, e Friedman com o pos-teste de Nemenyi, quando sao mais de duas;
  Holm          sobre todos os testes de uma afirmacao, isto e, os sete blocos de cada modelo em que ela
                e testada (MLP e ResNet nas suites; arvore e floresta no estudo de caso);
  base unica    leituras feitas numa base so (CIFAR-100, AWA, Pet, HELOC) nao admitem o teste e sao
                reportadas pela fracao das sementes em que se sustentam.

Os experimentos de pares e de contrafactual gravam em cada execucao um bloco `compare`:
{"<modelo>/<medida>": {"ours": metodo, "higher": bool, "values": {metodo: valor}}}, e este script o
le de forma generica (a afirmacao e "<medida>: ours > outro"; o Holm junta os modelos).

Uso:
    python stats.py
    python stats.py --suite tabular=outputs/tabular_suite --suite images=outputs/image_suite
"""

from __future__ import annotations

import argparse
import json
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon

from src import ablation as A
from src import suite as S

SUITES = {"tabular": "outputs/tabular_suite", "images": "outputs/image_suite", "cifar100": "outputs/cifar100_suite"}
ABLATIONS = {"tabular": "outputs/ablations/tabular", "images": "outputs/ablations/images",
             "cifar100": "outputs/ablations/cifar100"}
COMPARE = {"pares (MLP)": "outputs/tabular_differences", "contrafactual (MLP)": "outputs/mlp_counterfactual",
           "estudo de caso": "outputs/tree_case", "contrafactual (árvores)": "outputs/tree_counterfactual",
           "pares (MLP, sintético)": "outputs/synthetic_pairs", "estudo de caso (sintético)": "outputs/tree_case_synthetic"}

# valores criticos q_alfa do teste de Nemenyi para alfa = 0,05, k = 2..10 (Demsar, 2006, tabela 5)
NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def load_runs(path: str | Path) -> list[dict]:
    return [json.loads(f.read_text(encoding="utf-8")) for f in sorted(Path(path, "runs").glob("*.json"))]


def _num(v) -> float:
    return float("nan") if v is None else float(v)


# --------------------------------------------------------------------------
# testes
# --------------------------------------------------------------------------


def _wilcoxon(diff: np.ndarray) -> float:
    diff = diff[np.isfinite(diff)]
    if len(diff) < 2 or np.all(diff == 0):
        return float("nan")
    return float(wilcoxon(diff, zero_method="zsplit", alternative="two-sided").pvalue)


def _bootstrap(diff: np.ndarray, reps: int, rng) -> tuple[float, float]:
    diff = diff[np.isfinite(diff)]
    if len(diff) < 2:
        return float("nan"), float("nan")
    means = rng.choice(diff, size=(reps, len(diff)), replace=True).mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def holm(pvalues: list[float]) -> list[float]:
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    order = ok[np.argsort(p[ok])]
    m, running = len(order), 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        out[idx] = running
    return out.tolist()


def compare(runs: list[dict], get_mine, get_other, higher: bool, reps: int, rng) -> dict:
    """Uma afirmacao "mine > other" (ou "<", se `higher` e falso) sobre as unidades."""
    _, mine = S.units(runs, lambda r: _num(get_mine(r)))
    _, other = S.units(runs, lambda r: _num(get_other(r)))
    single = len({r["dataset"] for r in runs}) == 1
    diff = (mine - other) if higher else (other - mine)
    ok = np.isfinite(diff)
    row = {"n": int(ok.sum()), "unit": "sementes" if single else "bases",
           "fraction": float(np.mean(diff[ok] > 0)) if ok.any() else float("nan"),
           "mean_diff": float(np.mean(diff[ok])) if ok.any() else float("nan"),
           "ci": (float("nan"), float("nan")), "p": float("nan")}
    if not single:  # base unica: descritivo, sem teste
        row["ci"], row["p"] = _bootstrap(diff, reps, rng), _wilcoxon(diff)
    return row


def apply_holm(rows: list[dict]) -> None:
    """Holm dentro de cada afirmacao, sobre todos os seus testes (blocos × modelos)."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["claim"]].append(r)
    for group in groups.values():
        for row, adj in zip(group, holm([r["p"] for r in group])):
            row["p_holm"] = adj


def friedman_nemenyi(table: np.ndarray, methods: list[str], higher: bool = True) -> dict:
    """`table`: bases × metodos. Postos medios (1 = melhor) e diferenca critica de Nemenyi (alfa = 0,05).

    Um metodo indefinido em todas as bases sai antes; depois, sai toda base com algum metodo indefinido.
    """
    table = np.asarray(table, dtype=float) * (1 if higher else -1)
    cols = np.any(np.isfinite(table), 0)
    table, methods = table[:, cols], [m for m, c in zip(methods, cols) if c]
    t = table[np.all(np.isfinite(table), 1)]
    n, k = t.shape
    if n < 3 or k < 3:
        return {"n": int(n), "methods": methods, "p": float("nan"), "ranks": [float("nan")] * k, "cd": float("nan")}
    from scipy.stats import rankdata
    ranks = np.array([rankdata(-row) for row in t])
    p = float(friedmanchisquare(*t.T).pvalue)
    cd = NEMENYI_Q05.get(k, float("nan")) * np.sqrt(k * (k + 1) / (6.0 * n))
    return {"n": int(n), "methods": methods, "p": p, "ranks": ranks.mean(0).tolist(), "cd": float(cd)}


def _table_of(runs: list[dict], methods: list[str], get) -> np.ndarray:
    """bases × metodos, com a media entre sementes de cada base."""
    return np.stack([S.units(runs, lambda r, m=m: _num(get(r, m)))[1] for m in methods], 1)


# --------------------------------------------------------------------------
# familias de afirmacoes
# --------------------------------------------------------------------------


def suite_rows(families: dict[str, list[dict]], reps: int, rng) -> list[dict]:
    rows = []
    for label, reading, against in S.CLAIMS:
        for fam, runs in families.items():
            for b in runs[0]["blocks"]:
                # so as bases em que a leitura existe; se for uma so (AWA), vira descritivo por semente
                sub = [r for r in runs if np.isfinite(S.get_reading(r, b, reading, "joint"))]
                if not sub:
                    continue
                row = compare(sub, lambda r: S.get_reading(r, b, reading, "joint"),
                              lambda r: S.get_reading(r, b, reading, against), True, reps, rng)
                if len({r["dataset"] for r in sub}) == 1:
                    row["unit"] = f"sementes ({sub[0]['dataset']})"
                rows.append({"claim": label, "model": fam, "block": b, **row})
    return rows


def dating_rows(families: dict[str, list[dict]], reps: int, rng) -> list[dict]:
    """A datacao concorda com a intervencao? Spearman bruto e sem tendencia contra zero."""
    rows = []
    for kind in ("raw", "detrended"):
        for fam, runs in families.items():
            row = compare(runs, lambda r: r["dating"][kind], lambda r: 0.0, True, reps, rng)
            rows.append({"claim": f"datação ({'bruta' if kind == 'raw' else 'sem tendência'}) > 0", "model": fam,
                         "block": "—", **row})
    return rows


def ablation_rows(families: dict[str, list[dict]], reps: int, rng) -> list[dict]:
    rows = []
    for fam, runs in families.items():
        for b in runs[0]["blocks"]:
            for reading in A.READINGS:
                for rep in A.REPS[1:]:
                    rows.append({"claim": f"{reading}: produto > {A.LABEL[rep]}", "model": fam, "block": b,
                                 **compare(runs, lambda r: r["metrics"][b]["joint"][reading],
                                           lambda r: r["metrics"][b][rep][reading], True, reps, rng)})
                for rep in A.COMPOSITIONS[1:]:
                    rows.append({"claim": f"{reading}: {A.LABEL[rep]} > piso", "model": fam, "block": b,
                                 **compare(runs, lambda r: r["metrics"][b][rep][reading],
                                           lambda r: r["floor"][b][rep][reading], True, reps, rng)})
            # P1: a margem por k-vizinhos contra os sinais de confianca, e a vizinhanca contra as referencias
            for k in A.CONFIDENCE:
                rows.append({"claim": f"AUC do acerto: margem kNN > {A.LABEL[k]}", "model": fam, "block": b,
                             **compare(runs, lambda r: r["metrics"][b]["joint"]["correctness_auc"],
                                       lambda r: r["confidence"][k], True, reps, rng)})
            for k in ("knn_logits", "knn_last"):
                rows.append({"claim": f"k-vizinhos: Gram conjunta > {A.LABEL[k]}", "model": fam, "block": b,
                             **compare(runs, lambda r: r["metrics"][b]["joint"]["knn_pred"],
                                       lambda r: r["baselines"][k]["knn_pred"], True, reps, rng)})
                rows.append({"claim": f"AUC do acerto: margem kNN na conjunta > margem kNN {A.LABEL[k][len('k-vizinhos '):]}",
                             "model": fam, "block": b,
                             **compare(runs, lambda r: r["metrics"][b]["joint"]["correctness_auc"],
                                       lambda r: r["baselines"][k]["correctness_auc"], True, reps, rng)})
            # alem da saida: erros confiantes e combinacao com o softmax
            bo = lambda r, k: r.get("beyond_output", {}).get(b, {}).get(k)  # noqa: E731
            rows.append({"claim": "erros confiantes: AUC da margem kNN > 0,5", "model": fam, "block": b,
                         **compare(runs, lambda r: bo(r, "confident_margin"), lambda r: 0.5 if bo(r, "confident_margin")
                                   is not None else None, True, reps, rng)})
            rows.append({"claim": "erros confiantes: margem kNN > softmax máximo", "model": fam, "block": b,
                         **compare(runs, lambda r: bo(r, "confident_margin"), lambda r: bo(r, "confident_softmax"),
                                   True, reps, rng)})
            rows.append({"claim": "AUC do acerto: margem kNN + softmax > softmax máximo", "model": fam, "block": b,
                         **compare(runs, lambda r: bo(r, "combined"),
                                   lambda r: r["confidence"]["softmax"] if np.isfinite(_num(bo(r, "combined")))
                                   else None, True, reps, rng)})
    return [r for r in rows if r["n"] > 0]


def ablation_friedman(families: dict[str, list[dict]]) -> dict:
    out = {}
    for fam, runs in families.items():
        if len({r["dataset"] for r in runs}) < 3:
            continue
        for b in runs[0]["blocks"]:
            for reading in ("knn_pred", "correctness_auc"):
                t = _table_of(runs, list(A.REPS), lambda r, m: r["metrics"][b][m][reading])
                out[f"{fam}/{reading}/{b}"] = friedman_nemenyi(t, [A.LABEL[m] for m in A.REPS])
    return out


def compare_rows(experiments: dict[str, list[dict]], reps: int, rng) -> tuple[list[dict], dict]:
    """Os blocos `compare` dos experimentos de pares e de contrafactual."""
    rows, friedman = [], {}
    for exp, runs in experiments.items():
        keys = list(dict.fromkeys(k for r in runs for k in r.get("compare", {})))
        for key in keys:
            sub = [r for r in runs if key in r.get("compare", {})]
            spec = sub[0]["compare"][key]
            model, metric = key.split("/", 1) if "/" in key else ("—", key)
            methods = list(spec["values"])
            ours, higher = spec["ours"], spec["higher"]
            for other in methods:
                if other == ours:
                    continue
                row = compare(sub, lambda r: r["compare"][key]["values"].get(ours),
                              lambda r: r["compare"][key]["values"].get(other), higher, reps, rng)
                rows.append({"claim": f"{exp}: {metric}: {ours} {'>' if higher else '<'} {other}", "model": model,
                             "block": "—", **row})
            if len({r["dataset"] for r in sub}) >= 3 and len(methods) >= 3:
                t = _table_of(sub, methods, lambda r, m: r["compare"][key]["values"].get(m))
                friedman[f"{exp}/{key}"] = friedman_nemenyi(t, methods, higher)
    return rows, friedman


# --------------------------------------------------------------------------
# relatorio
# --------------------------------------------------------------------------


def _f(v, d=3) -> str:
    return "—" if v is None or not np.isfinite(v) else f"{v:.{d}f}".replace(".", ",")


def _p(v) -> str:
    if v is None or not np.isfinite(v):
        return "—"
    return "< 0,001" if v < 1e-3 else _f(v, 3)


def tests_table(rows: list[dict]) -> list[str]:
    L = ["| afirmação | modelo | bloco | unidades | fração | diferença média | IC 95% | p | p (Holm) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lo, hi = r["ci"]
        L.append(f"| {r['claim']} | {r['model']} | {r['block']} | {r['n']} {r['unit']} | {_f(r['fraction'], 2)} | "
                 f"{_f(r['mean_diff'])} | [{_f(lo)}; {_f(hi)}] | {_p(r['p'])} | {_p(r.get('p_holm'))} |")
    return L + [""]


def friedman_lines(title: str, res: dict) -> list[str]:
    L = [f"**{title}**: {res['n']} bases, Friedman p = {_p(res['p'])}, diferença crítica de Nemenyi "
         f"{_f(res['cd'], 2)}.\n", "| método | posto médio |", "|---|---|"]
    for m, rk in sorted(zip(res["methods"], res["ranks"]), key=lambda x: x[1]):
        L.append(f"| {m} | {_f(rk, 2)} |")
    return L + [""]


def _families(paths: dict[str, str]) -> tuple[dict, dict]:
    """(familias com varias bases, familias de base unica)."""
    multi, single = {}, {}
    for name, path in paths.items():
        runs = load_runs(path)
        if runs:
            (multi if len({r["dataset"] for r in runs}) > 1 else single)[name] = runs
    return multi, single


def main() -> None:
    warnings.simplefilter("ignore", RuntimeWarning)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", action="append", default=[], help="nome=pasta de uma suite")
    ap.add_argument("--ablation", action="append", default=[], help="nome=pasta de uma ablacao")
    ap.add_argument("--compare", action="append", default=[], help="nome=pasta de um experimento com `compare`")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/stats")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result: dict = {}
    L = ["# Análise estatística\n",
         "Unidade: a base (média entre sementes). Fração = fração das unidades em que a afirmação se sustenta "
         "(estrita). Wilcoxon bilateral; Holm sobre todos os testes de uma afirmação (blocos × modelos). "
         "Leituras de uma base só: fração das sementes, sem teste.\n"]

    multi, single = _families(SUITES | dict(s.split("=", 1) for s in args.suite))
    rows = suite_rows(multi, args.bootstrap, rng) + suite_rows(single, args.bootstrap, rng)
    apply_holm(rows)
    dat = dating_rows(multi, args.bootstrap, rng) + dating_rows(single, args.bootstrap, rng)
    apply_holm(dat)
    result["suite"], result["dating"] = rows, dat
    L += ["## Suítes (P1, P2, P3, P7)\n"] + tests_table(rows) + ["## Datação (P6)\n"] + tests_table(dat)

    multi, single = _families(ABLATIONS | dict(s.split("=", 1) for s in args.ablation))
    rows = ablation_rows(multi, args.bootstrap, rng) + ablation_rows(single, args.bootstrap, rng)
    apply_holm(rows)
    fried = ablation_friedman(multi)
    result["ablations"], result["ablation_friedman"] = rows, fried
    L += ["## Ablações e referências (P1, P2)\n"] + tests_table(rows)
    for k, res in fried.items():
        L += friedman_lines(k, res)

    experiments = {}
    for name, path in (COMPARE | dict(s.split("=", 1) for s in args.compare)).items():
        runs = load_runs(path)
        if runs:
            experiments[name] = runs
    rows, fried = compare_rows(experiments, args.bootstrap, rng)
    apply_holm(rows)
    result["compare"], result["compare_friedman"] = rows, fried
    L += ["## Pares, contrafactuais e estudo de caso (P5, P1 e P6 nas árvores)\n"] + tests_table(rows)
    for k, res in fried.items():
        L += friedman_lines(k, res)

    (out / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    S.save_json(out / "stats.json", result)
    print(f"pronto: {out}/")


if __name__ == "__main__":
    main()
