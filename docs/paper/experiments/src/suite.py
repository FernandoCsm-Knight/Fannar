"""Leituras do espaco de representacao (P1, P2, P3, P6, P7), pisos e agregacao.

As suites (`tabular_suite.py`, `image_suite.py`) diferem so em como obtem as fontes (MLP sobre
vetores, ResNet sobre imagens); tudo o que se mede depois e este modulo. Cada leitura e feita na
Gram conjunta e em cada fonte isolada (A, Ω, W), e a conjunta tem ao lado o piso cruzado: a mesma
construcao no modelo nao treinado (os mesmos pesos iniciais) contra o comportamento do treinado.
O alvo da margem de Ω e fixo (a primeira classe).

Leituras, por bloco:

  knn_pred         k-vizinhos leave-one-out (k = 5) contra a predicao              P1
  correctness_auc  AUC da margem por k-vizinhos γ_k para o acerto                 P1
  confusion_soft   Spearman entre a proximidade dos pares de classes e a confusao
                   suave (probabilidade media, simetrizada, teste inteiro)         P1
  containment_k    fracao das direcoes de classe contida em V_r, r = Q − 1         P3
  e_ratio_auc_k    AUC de Ê_ratio para o erro, r = Q − 1                           P3
  semantic         P7: AUC da proximidade para "mesma superclasse" (CIFAR-100) ou
                   Spearman com a similaridade dos atributos (AWA)

Datacao (P6): Spearman, ao longo dos blocos, entre a estabilidade 1 − R(ℓ, 2) e a curva de
k-vizinhos da conjunta, bruto e sobre as diferencas entre blocos consecutivos.

Uma representacao degenerada (Gram bruta com similaridade 1 entre todos os pares, como Ω no
ultimo bloco sob alvo fixo) e marcada indefinida. Comparacoes entre representacoes sao estritas.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from .behaviour import class_distance_matrix, correctness_auc, knn_loo
from .geometry import gram_distance
from .sources import block_grams
from .spectral import auc, spectral_readings

REPS = ("joint", "activations", "grads", "params")
SINGLES = REPS[1:]
READINGS = ("knn_pred", "correctness_auc", "confusion_soft", "containment_k", "e_ratio_auc_k", "semantic")

# (rotulo, leitura, comparada com): "floor" = piso cruzado; um nome de representacao = a mesma
# leitura naquela fonte isolada (P2: a composicao so acrescenta se superar a melhor delas)
CLAIMS = ([(f"{r}: conjunta > piso", r, "floor") for r in READINGS]
          + [(f"{r}: conjunta > só {s}", r, s) for r in READINGS for s in SINGLES]
          # P7: alem do que a confusao do proprio modelo ja expressa
          + [("semantic: conjunta > confusão suave", "semantic", "behaviour")])

LABELS = {
    "knn_pred": "k-vizinhos contra a predição",
    "correctness_auc": "AUC da margem por k-vizinhos para o acerto",
    "confusion_soft": "Spearman com a confusão suave",
    "containment_k": "contenção das direções de classe em $V_r$, r = Q − 1",
    "e_ratio_auc_k": "AUC de Ê_ratio para o erro, r = Q − 1",
    "semantic": "organização semântica (P7)",
}


# --------------------------------------------------------------------------
# comportamento e intervencao
# --------------------------------------------------------------------------


@torch.no_grad()
def flip_rates(model, x: torch.Tensor, device: torch.device, sigmas, seed: int, batch: int = 256) -> dict:
    """R(ℓ, σ): fracao de predicoes que mudam ao somar σ·s_ℓ·ε a saida de cada bloco (eq. `intervencao`).

    s_ℓ e o desvio por canal, tomado sobre as amostras e, em mapas de convolucao, tambem sobre as
    posicoes, de modo que σ e a mesma fracao do sinal em qualquer bloco.
    """
    model.eval()
    blocks = model.block_names

    def run():
        outs = []
        for s in range(0, len(x), batch):
            outs.append(model(x[s : s + batch].to(device)).argmax(1))
        return torch.cat(outs)

    stats = {b: [0.0, 0.0, 0] for b in blocks}  # soma, soma dos quadrados, contagem por canal

    def collect(b):
        def fn(_m, _i, o):
            dims = [0, *range(2, o.dim())]
            st = stats[b]
            st[0] = st[0] + o.double().sum(dims)
            st[1] = st[1] + (o.double() ** 2).sum(dims)
            st[2] += o.numel() // o.shape[1]
        return fn

    handles = [model.get_block(b).register_forward_hook(collect(b)) for b in blocks]
    clean = run()
    for h in handles:
        h.remove()
    std = {}
    for b, (s1, s2, n) in stats.items():
        var = torch.clamp(s2 / n - (s1 / n) ** 2, min=0.0)
        std[b] = var.sqrt().float()
    gen = torch.Generator(device=device).manual_seed(seed)
    out = {}
    for b in blocks:
        for sigma in sigmas:
            def noisy(_m, _i, o, b=b, sigma=sigma):
                shape = [1, -1] + [1] * (o.dim() - 2)
                return o + sigma * std[b].view(shape) * torch.randn(o.shape, generator=gen, device=o.device)
            h = model.get_block(b).register_forward_hook(noisy)
            out[f"{b}@{sigma:g}"] = float((run() != clean).float().mean())
            h.remove()
    return out


def soft_confusion(probs: np.ndarray, labels: np.ndarray, n_classes: int) -> np.ndarray:
    """S_ab + S_ba, com S_ab a probabilidade media que o modelo da a b nas amostras de a."""
    soft = np.zeros((n_classes, n_classes))
    for a in range(n_classes):
        members = labels == a
        if members.any():
            soft[a] = probs[members].mean(0)
    soft = soft + soft.T
    np.fill_diagonal(soft, 0.0)
    return soft


def semantic_score(proximity: np.ndarray, semantic: dict) -> float:
    """P7 sobre uma proximidade entre classes (Q, Q): AUC para "mesmo grupo" ou Spearman com atributos."""
    iu = np.triu_indices(len(proximity), k=1)
    x, ref = proximity[iu], semantic["matrix"][iu]
    if not np.isfinite(x).all() or np.std(x) == 0:
        return float("nan")
    if semantic["kind"] == "auc":
        return auc(x, ref.astype(bool))
    return float(spearmanr(x, ref).statistic)


def behaviour_references(probs: np.ndarray, labels: np.ndarray, n_classes: int,
                         semantic: dict | None = None) -> dict:
    """Confusao suave no teste inteiro e, em P7, a mesma leitura semantica feita sobre ela.

    `semantic` = {"kind": "auc", "matrix": mesmo grupo (Q, Q)} ou {"kind": "spearman", "matrix":
    similaridade dos atributos (Q, Q)}. A leitura sobre a confusao suave e a referencia de
    comportamento: se ela ja reproduz a organizacao, a geometria pode estar so refletindo-a.
    """
    out = {"soft": soft_confusion(probs, labels, n_classes)}
    if semantic is not None:
        out["semantic"] = semantic
        out["behaviour_semantic"] = semantic_score(out["soft"], semantic)
    return out


def class_agreement(d: np.ndarray, labels: np.ndarray, n_classes: int, reference: np.ndarray) -> float:
    """Spearman entre a proximidade dos pares de classes e uma referencia de confusao."""
    m = class_distance_matrix(d, labels, n_classes)
    iu = np.triu_indices(n_classes, k=1)
    x, y = -m[iu], reference[iu]
    if not np.isfinite(x).all() or np.std(y) == 0 or np.std(x) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


# --------------------------------------------------------------------------
# leituras
# --------------------------------------------------------------------------


def readings(d, gram, labels, preds, n_classes, cfg, refs, raw=None, readings_=READINGS) -> dict:
    """As leituras de uma representacao; NaN onde a condicao de validade falha.

    A AUC do acerto e a de Ê_ratio exigem pelo menos `cfg.min_errors` erros e acertos na amostra; a
    confusao suave exige Q ≥ 5 (com menos classes ha no maximo 6 pares). `gram=None` (distancias
    que nao vem de uma Gram, como os k-vizinhos nos logits) deixa as leituras espectrais indefinidas.
    """
    nan = float("nan")
    out = {k: nan for k in readings_}
    if raw is not None and float(np.min(raw)) > 1.0 - 1e-6:
        return out | {"degenerate": True}
    errors = preds != labels
    enough = cfg.min_errors <= int(errors.sum()) <= len(labels) - cfg.min_errors
    out["knn_pred"] = knn_loo(d, preds, cfg.k)
    if enough:
        out["correctness_auc"] = correctness_auc(d, labels, preds, n_classes, cfg.k)
    if "confusion_soft" in out and n_classes >= 5:
        out["confusion_soft"] = class_agreement(d, labels, n_classes, refs["soft"])
    if "semantic" in out and "semantic" in refs:
        out["semantic"] = semantic_score(-class_distance_matrix(d, labels, n_classes), refs["semantic"])
    if gram is not None and ("containment_k" in out or "e_ratio_auc_k" in out):
        s = spectral_readings(gram, preds, errors if enough else None, n_classes)
        out |= {k: v for k, v in s.items() if k in out}
    return out


def dating(stability: list[float], curve: list[float]) -> dict:
    """Spearman ao longo dos blocos, bruto e sobre as diferencas consecutivas (sem a tendencia)."""
    def rho(a, b):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 3 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
            return float("nan")
        return float(spearmanr(a[ok], b[ok]).statistic)
    return {"raw": rho(stability, curve), "detrended": rho(np.diff(stability), np.diff(curve))}


def analyse(sources: dict, sources_u: dict, blocks: list[str], labels, preds, refs,
            stability: list[float], cfg, device) -> dict:
    """Todas as leituras de uma execucao, por bloco: conjunta, fontes isoladas e piso cruzado."""
    n_classes = len(refs["soft"])
    metrics, floor = {}, {}
    for b in blocks:
        g = block_grams(sources[b], cfg.shift, "trace_center", device)
        g_u = block_grams(sources_u[b], cfg.shift, "trace_center", device)
        metrics[b] = {rep: readings(gram_distance(g[rep]), g[rep], labels, preds, n_classes, cfg, refs,
                                    g["_raw"][rep]) for rep in REPS}
        floor[b] = readings(gram_distance(g_u["joint"]), g_u["joint"], labels, preds, n_classes, cfg, refs,
                            g_u["_raw"]["joint"])
    curve = [metrics[b]["joint"]["knn_pred"] for b in blocks]
    return {"metrics": metrics, "floor": floor, "dating": dating(stability, curve)}


# --------------------------------------------------------------------------
# execucao, agregacao e relatorio
# --------------------------------------------------------------------------


def save_json(path: Path, obj) -> None:
    """Gravacao atomica: uma interrupcao no meio nao deixa um arquivo truncado."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, default=float), encoding="utf-8")
    tmp.replace(path)


def run_all(keys: list[tuple[str, int]], run_fn, out: Path, describe=None) -> list[dict]:
    """Executa cada (base, semente), com retomada: o que ja tem `runs/<base>_s<semente>.json` e lido."""
    runs = []
    for name, seed in keys:
        path = out / "runs" / f"{name}_s{seed}.json"
        if path.exists():
            runs.append(json.loads(path.read_text(encoding="utf-8")))
            continue
        t = time.time()
        r = run_fn(name, seed)
        save_json(path, r)
        runs.append(r)
        extra = describe(r) if describe else ""
        print(f"{name:14s} semente {seed}: teste {r.get('test_acc', float('nan')):.3f} {extra}"
              f"({time.time() - t:.0f}s)", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return runs


def describe_suite(r: dict) -> str:
    return (f"erros na amostra {r['sample_errors']:3d}, datação ρ {r['dating']['raw']:+.2f} "
            f"(sem tendência {r['dating']['detrended']:+.2f}) ")


def get_reading(r: dict, b: str, reading: str, source: str) -> float:
    if source == "behaviour":  # a leitura semantica sobre a confusao suave, uma por execucao
        v = r.get("behaviour_semantic")
        return float("nan") if v is None else float(v)
    v = (r["floor"][b] if source == "floor" else r["metrics"][b][source]).get(reading)
    return float("nan") if v is None else float(v)


def units(runs: list[dict], get) -> tuple[list[str], np.ndarray]:
    """Um valor por base (media entre sementes); com uma base so, um por semente (descritivo)."""
    names = list(dict.fromkeys(r["dataset"] for r in runs))
    if len(names) == 1:
        return [f"s{r['seed']}" for r in runs], np.array([get(r) for r in runs], dtype=float)
    with np.errstate(all="ignore"):
        vals = [np.nanmean([get(r) for r in runs if r["dataset"] == n]) for n in names]
    return names, np.array(vals, dtype=float)


def claim_fractions(runs: list[dict]) -> dict:
    """Fracao das unidades (bases, ou sementes numa base so) em que cada afirmacao se sustenta."""
    blocks = runs[0]["blocks"]
    out = {}
    for label, reading, against in CLAIMS:
        out[label] = {}
        for b in blocks:
            # so as bases em que a leitura existe (a semantica, por exemplo, so na AWA e no CIFAR-100)
            sub = [r for r in runs if np.isfinite(get_reading(r, b, reading, "joint"))] or runs
            _, mine = units(sub, lambda r: get_reading(r, b, reading, "joint"))
            _, other = units(sub, lambda r: get_reading(r, b, reading, against))
            ok = np.isfinite(mine) & np.isfinite(other)
            out[label][b] = (float(np.mean(mine[ok] > other[ok])) if ok.any() else float("nan"), int(ok.sum()))
    return out


def summarize(runs: list[dict]) -> dict:
    warnings.simplefilter("ignore", RuntimeWarning)  # medias de leituras indefinidas em todas as unidades
    blocks = runs[0]["blocks"]
    names = list(dict.fromkeys(r["dataset"] for r in runs))
    per = {}
    for n in names:
        rs = [r for r in runs if r["dataset"] == n]
        e = {"n_classes": rs[0]["n_classes"], "n_runs": len(rs),
             "test_acc": [float(np.mean([r["test_acc"] for r in rs])), float(np.std([r["test_acc"] for r in rs]))],
             "sample_errors": float(np.mean([r["sample_errors"] for r in rs]))}
        for k in ("raw", "detrended"):
            v = np.array([r["dating"][k] for r in rs], dtype=float)
            e[f"dating_{k}"] = [float(np.nanmean(v)), float(np.nanstd(v))] if np.isfinite(v).any() else [np.nan, np.nan]
        if "behaviour_semantic" in rs[0]:
            e["behaviour_semantic"] = float(np.nanmean([r["behaviour_semantic"] for r in rs]))
        for reading in READINGS:
            for source in (*REPS, "floor"):
                vals = np.array([[get_reading(r, b, reading, source) for b in blocks] for r in rs], dtype=float)
                with np.errstate(all="ignore"):
                    e[f"{reading}/{source}"] = [np.nanmean(vals, 0).tolist(), np.nanstd(vals, 0).tolist()]
        per[n] = e
    across = {}
    for reading in READINGS:
        for source in (*REPS, "floor"):
            means = np.array([per[n][f"{reading}/{source}"][0] for n in names], dtype=float)
            with np.errstate(all="ignore"):
                across[f"{reading}/{source}"] = [np.nanmean(means, 0).tolist(), np.nanstd(means, 0).tolist()]
    return {"blocks": blocks, "datasets": names, "per_dataset": per, "across": across,
            "claims": claim_fractions(runs)}


def _pm(m, s, digits=3):
    if m is None or not np.isfinite(m):
        return "—"
    return f"{m:.{digits}f} ± {s:.{digits}f}".replace(".", ",")


def write_tables(summary: dict, path: Path, title: str) -> None:
    blocks, names = summary["blocks"], summary["datasets"]
    single = len(names) == 1
    L = [f"# {title}\n",
         ("Média ± desvio entre sementes por base; nas linhas finais, média ± desvio **entre bases** das médias.\n"
          if not single else "Uma base só: média ± desvio **entre sementes**.\n"),
         "## Bases\n", "| base | classes | acurácia de teste | erros na amostra | datação (bruta) | datação (sem tendência) |",
         "|---|---|---|---|---|---|"]
    for n in names:
        e = summary["per_dataset"][n]
        L.append(f"| {n} | {e['n_classes']} | {_pm(*e['test_acc'])} | {e['sample_errors']:.0f} | "
                 f"{_pm(*e['dating_raw'], 2)} | {_pm(*e['dating_detrended'], 2)} |")
        if "behaviour_semantic" in e:
            L.append(f"| ↳ leitura semântica sobre a confusão suave (referência de P7) | | "
                     f"{e['behaviour_semantic']:.3f} | | | |".replace(".", ","))
    L.append("")
    head, rule = "| | " + " | ".join(blocks) + " |", "|---|" + "---|" * len(blocks)
    for reading, label in LABELS.items():
        if all(not np.isfinite(v) for v in summary["across"][f"{reading}/joint"][0]):
            continue
        L += [f"## {label}\n", head, rule]
        if not single:
            for n in names:
                m, s = summary["per_dataset"][n][f"{reading}/joint"]
                L.append(f"| {n} | " + " | ".join(_pm(a, b) for a, b in zip(m, s)) + " |")
        for source, name in (("joint", "**conjunta**"), ("activations", "só A"), ("grads", "só Ω"),
                             ("params", "só W"), ("floor", "piso cruzado")):
            m, s = (summary["per_dataset"][names[0]] if single else summary["across"])[f"{reading}/{source}"]
            L.append(f"| {name} | " + " | ".join(_pm(a, b) for a, b in zip(m, s)) + " |")
        L.append("")
    unit = "sementes" if single else "bases"
    L += [f"## Fração das {unit} em que cada afirmação se sustenta\n",
          "Fração (e número de unidades válidas) por bloco; os testes estão em `stats.py`.\n", head, rule]
    for claim, per_block in summary["claims"].items():
        cells = ["—" if not np.isfinite(f) else f"{f:.2f} ({c})".replace(".", ",") for f, c in
                 (per_block[b] for b in blocks)]
        if any(c != "—" for c in cells):
            L.append(f"| {claim} | " + " | ".join(cells) + " |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def report(runs: list[dict], out: Path, title: str, plot_fn=None) -> dict:
    s = summarize(runs)
    save_json(out / "summary.json", s)
    write_tables(s, out / "tables.md", title)
    if plot_fn is not None:
        plot_fn(s, str(out / "suite.png"))
    return s
