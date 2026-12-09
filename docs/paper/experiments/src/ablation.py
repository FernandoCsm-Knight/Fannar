"""Ablacoes da composicao (P2) e referencias de confianca e de vizinhanca (P1).

A suite (`suite.py`) compara a Gram conjunta com cada fonte isolada, o que mostra se *juntar*
as fontes ajuda, mas nao se a forma *multiplicativa* e o que ajuda, nem se a normalizacao
angular T_a e o deslocamento por J importam. Este modulo constroi, com as mesmas fontes, as
alternativas que isolam cada escolha (e repete as tres fontes isoladas, para o teste de Friedman):

  joint       G = Π_l (T_a(K_l) + J)/2            a composicao do artigo
  additive    G = (1/d) Σ_l (T_a(K_l) + J)/2      a soma, com a mesma T_a e o mesmo J
  no_angular  G = Π_l (K_l/m_l + J)/2             sem T_a (m_l = media da diagonal de K_l)
  no_shift    G = Π_l T_a(K_l)                    sem o deslocamento por J
  no_both     G = Π_l K_l/m_l                     sem T_a e sem J

Soma e concatenacao. Com kernel linear e fontes normalizadas, a Gram angular da concatenacao
[u_1/|u_1|, ..., u_d/|u_d|] e exatamente a media das Grams angulares das fontes (o produto
interno da concatenacao e a soma dos cossenos, e a norma e √d). Depois do deslocamento, a
"Gram da concatenacao" e a "soma ponderada com pesos iguais" sao a mesma matriz, e `additive`
cobre as duas.

Todas passam pela mesma transformacao final da conjunta (T_tr ∘ T_c) e pelas mesmas leituras
de `suite.readings`, e cada uma tem o seu piso cruzado (a mesma construcao na rede nao
treinada). Alem disso:

  item (b)  a AUC da margem por k-vizinhos para o acerto e comparada a sinais de confianca que nao
            precisam do metodo: probabilidade maxima do softmax (Hendrycks & Gimpel, 2017),
            margem entre os dois maiores logits, trust score (Jiang et al., 2018, sem a
            filtragem por densidade, alpha = 0) e distancia de Mahalanobis com covariancia
            compartilhada (Lee et al., 2018), as duas ultimas nas ativacoes do ultimo bloco
            com medias de classe tiradas do treino;
  item (c)  k-vizinhos contra a predicao (e a mesma margem por k-vizinhos) na distancia euclidiana
            dos logits e das ativacoes do ultimo bloco, que com o colapso neural recuperam a predicao
            quase por construcao;
  item (d)  se a margem da conjunta traz informacao que a saida nao tem: (i) a AUC da margem so
            entre os objetos de softmax maximo acima da mediana (os erros confiantes, que o softmax
            nao ve), ao lado da AUC do proprio softmax nesse recorte; (ii) a AUC fora da dobra de
            uma regressao logistica sobre [margem, logit do softmax maximo] (validacao cruzada
            estratificada), contra a do softmax sozinho.
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import suite as S
from .behaviour import knn_margin
from .geometry import euclidean, gram_distance, inner_product
from .kernels import apply_transform, hadamard, project_psd
from .sources import SOURCE_KEYS
from .spectral import auc as _auc

COMPOSITIONS = ("joint", "additive", "no_angular", "no_shift", "no_both")
SINGLES = ("activations", "grads", "params")
REPS = (*COMPOSITIONS, *SINGLES)
READINGS = S.READINGS
CONFIDENCE = ("softmax", "logit_margin", "trust_score", "mahalanobis")
BEYOND = ("confident_margin", "confident_softmax", "combined")

LABEL = {
    "joint": r"produto (conjunta)",
    "additive": r"soma (= concatenação)",
    "no_angular": r"produto sem $T_a$",
    "no_shift": r"produto sem $\mathbf{J}$",
    "no_both": r"produto sem $T_a$ e sem $\mathbf{J}$",
    "activations": r"só $A$",
    "grads": r"só $\Omega$",
    "params": r"só $W$",
    "softmax": "softmax máximo",
    "logit_margin": "margem dos logits",
    "trust_score": "trust score",
    "mahalanobis": "Mahalanobis",
    "geometric": "margem geométrica",
    "knn_logits": "k-vizinhos nos logits",
    "knn_last": "k-vizinhos nas ativações finais",
}


# --------------------------------------------------------------------------
# composicoes
# --------------------------------------------------------------------------


def _shifted(k: np.ndarray, shift: float) -> np.ndarray:
    return (k + shift) / (1.0 + shift)


def composition_grams(block_sources: dict, shift: float = 1.0, device=None) -> dict:
    """As cinco composicoes e as duas fontes isoladas de um bloco, ja transformadas.

    Como em `sources.block_grams`, cada matriz passa por `project_psd` e por T_tr ∘ T_c; as
    matrizes brutas com diagonal 1 vao em `_raw`, que e o que `suite.readings` usa para
    reconhecer uma representacao degenerada.
    """
    inner = {k: inner_product(block_sources[k], device) for k in SOURCE_KEYS}
    angular = {k: apply_transform(v, "angular") for k, v in inner.items()}
    linear = {k: v / max(float(np.mean(np.diag(v))), 1e-12) for k, v in inner.items()}

    raw = {
        "joint": hadamard([_shifted(angular[k], shift) for k in SOURCE_KEYS]),
        "additive": np.mean([_shifted(angular[k], shift) for k in SOURCE_KEYS], axis=0),
        "no_angular": hadamard([_shifted(linear[k], shift) for k in SOURCE_KEYS]),
        "no_shift": hadamard([angular[k] for k in SOURCE_KEYS]),
        "no_both": hadamard([linear[k] for k in SOURCE_KEYS]),
    } | {k: _shifted(angular[k], shift) for k in SINGLES}
    out = {k: apply_transform(project_psd(v), "trace_center") for k, v in raw.items()}
    # sem T_a a diagonal nao e 1 e o teste de degenerescencia de `readings` nao se aplica
    out["_raw"] = {k: (v if k not in ("no_angular", "no_both") else None) for k, v in raw.items()}
    return out


# --------------------------------------------------------------------------
# confianca
# --------------------------------------------------------------------------


def _sq_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d2 = (a**2).sum(1)[:, None] + (b**2).sum(1)[None, :] - 2.0 * a @ b.T
    return np.maximum(d2, 0.0)


def trust_score(feats: np.ndarray, preds: np.ndarray, train: np.ndarray, train_labels: np.ndarray,
                n_classes: int) -> np.ndarray:
    """d(x, classe vizinha mais proxima) / d(x, classe predita), no treino (Jiang et al., 2018)."""
    nearest = np.full((len(feats), n_classes), np.inf)
    for c in range(n_classes):
        members = train[train_labels == c]
        if len(members):
            nearest[:, c] = np.sqrt(_sq_dist(feats, members).min(1))
    rows = np.arange(len(feats))
    own = nearest[rows, preds]
    other = nearest.copy()
    other[rows, preds] = np.inf
    return other.min(1) / np.maximum(own, 1e-12)


def mahalanobis_score(feats: np.ndarray, train: np.ndarray, train_labels: np.ndarray,
                      n_classes: int) -> np.ndarray:
    """−min_c (x − μ_c)ᵀ Σ⁻¹ (x − μ_c), Σ compartilhada e encolhida (Ledoit-Wolf)."""
    present = [c for c in range(n_classes) if (train_labels == c).any()]
    means = np.stack([train[train_labels == c].mean(0) for c in present])
    centred = train - means[np.searchsorted(present, train_labels)]
    precision = LedoitWolf().fit(centred).precision_
    dist = np.stack([np.einsum("nd,de,ne->n", feats - m, precision, feats - m) for m in means], 1)
    return -dist.min(1)


def softmax_max(logits: np.ndarray) -> np.ndarray:
    z = np.exp(logits - logits.max(1, keepdims=True))
    return (z / z.sum(1, keepdims=True)).max(1)


def confidence_aucs(logits: np.ndarray, labels: np.ndarray, feats: np.ndarray, train: np.ndarray,
                    train_labels: np.ndarray) -> dict:
    """AUC de cada sinal de confianca para o acerto, na mesma amostra das leituras."""
    n_classes = logits.shape[1]
    preds = logits.argmax(1)
    correct = preds == labels
    top2 = np.sort(logits, axis=1)[:, -2:]
    scores = {
        "softmax": softmax_max(logits),
        "logit_margin": top2[:, 1] - top2[:, 0],
        "trust_score": trust_score(feats, preds, train, train_labels, n_classes),
        "mahalanobis": mahalanobis_score(feats, train, train_labels, n_classes),
    }
    return {k: _auc(v, correct) for k, v in scores.items()}


MIN_CONFIDENT_ERRORS = 5  # erros (e acertos) minimos no recorte de softmax alto


def beyond_output(margin: np.ndarray, msp: np.ndarray, correct: np.ndarray, min_errors: int) -> dict:
    """Item (d): a margem detecta o que o softmax nao ve, e soma a ele?

    confident_margin / confident_softmax: AUC da margem e do softmax so entre os objetos de softmax
    maximo acima da mediana (indefinidas com menos de `MIN_CONFIDENT_ERRORS` erros ou acertos ali).
    combined: AUC fora da dobra da regressao logistica sobre [margem, logit(softmax)], ate 5 dobras
    estratificadas (indefinida com menos de `min_errors` erros ou acertos na amostra).
    """
    nan = float("nan")
    out = {"confident_margin": nan, "confident_softmax": nan, "confident_errors": 0, "combined": nan}
    top = msp >= np.median(msp)
    errs = int((~correct[top]).sum())
    out["confident_errors"] = errs
    if MIN_CONFIDENT_ERRORS <= errs <= int(top.sum()) - MIN_CONFIDENT_ERRORS:
        out["confident_margin"] = _auc(margin[top], correct[top])
        out["confident_softmax"] = _auc(msp[top], correct[top])
    n_err = int((~correct).sum())
    if min_errors <= n_err <= len(correct) - min_errors:
        p = np.clip(msp, 1e-6, 1 - 1e-6)
        X = np.column_stack([margin, np.log(p / (1 - p))])
        folds = StratifiedKFold(n_splits=min(5, n_err), shuffle=True, random_state=0)
        clf = make_pipeline(StandardScaler(), LogisticRegression())
        proba = cross_val_predict(clf, X, correct.astype(int), cv=folds, method="predict_proba")[:, 1]
        out["combined"] = _auc(proba, correct)
    return out


# --------------------------------------------------------------------------
# uma execucao
# --------------------------------------------------------------------------


def _subset(r: dict) -> dict:
    return {k: r.get(k, float("nan")) for k in (*READINGS, "degenerate")}


def analyse(sources: dict, sources_u: dict, blocks: list[str], labels, preds, logits, refs,
            feats: np.ndarray, train_feats: np.ndarray, train_labels: np.ndarray, cfg, device) -> dict:
    """Leituras de cada composicao por bloco, com piso cruzado, e as referencias de (b) e (c)."""
    n_classes = logits.shape[1]
    metrics, floor, beyond = {}, {}, {}
    msp, correct = softmax_max(logits), preds == labels
    for b in blocks:
        g = composition_grams(sources[b], cfg.shift, device)
        g_u = composition_grams(sources_u[b], cfg.shift, device)
        metrics[b] = {rep: _subset(S.readings(gram_distance(g[rep]), g[rep], labels, preds, n_classes, cfg,
                                              refs, g["_raw"][rep])) for rep in REPS}
        floor[b] = {rep: _subset(S.readings(gram_distance(g_u[rep]), g_u[rep], labels, preds, n_classes, cfg,
                                            refs, g_u["_raw"][rep])) for rep in COMPOSITIONS}
        if metrics[b]["joint"].get("degenerate") is not True:
            margin = knn_margin(gram_distance(g["joint"]), preds, n_classes, cfg.k)
            beyond[b] = beyond_output(margin, msp, correct, cfg.min_errors)
    last = sources[blocks[-1]]["activations"]
    baselines = {
        "knn_logits": _subset(S.readings(euclidean(logits), None, labels, preds, n_classes, cfg, refs)),
        "knn_last": _subset(S.readings(euclidean(last), None, labels, preds, n_classes, cfg, refs)),
    }
    return {"metrics": metrics, "floor": floor, "baselines": baselines, "beyond_output": beyond,
            "confidence": confidence_aucs(logits, labels, feats, train_feats, train_labels)}


# --------------------------------------------------------------------------
# agregacao
# --------------------------------------------------------------------------


def _num(v) -> float:
    return float("nan") if v is None else float(v)


def summarize(runs: list[dict]) -> dict:
    """Media entre bases (das medias entre sementes) e fracao das unidades (bases, ou sementes numa
    base so) em que a conjunta supera estritamente cada alternativa e em que cada uma supera o piso."""
    warnings.simplefilter("ignore", RuntimeWarning)
    blocks = runs[0]["blocks"]
    names = list(dict.fromkeys(r["dataset"] for r in runs))

    def mean(get):
        out = [S.units(runs, lambda r: _num(get(r, b)))[1] for b in blocks]
        return [float(np.nanmean(u)) for u in out], [float(np.nanstd(u)) for u in out]

    def frac(get_a, get_b):
        out = []
        for b in blocks:
            x = S.units(runs, lambda r: _num(get_a(r, b)))[1]
            y = S.units(runs, lambda r: _num(get_b(r, b)))[1]
            ok = np.isfinite(x) & np.isfinite(y)
            out.append(float(np.mean(x[ok] > y[ok])) if ok.any() else float("nan"))
        return out

    out = {"blocks": blocks, "datasets": names, "n_runs": len(runs), "mean": {}, "floor": {}, "wins": {},
           "above_floor": {}}
    for reading in READINGS:
        for rep in REPS:
            out["mean"][f"{reading}/{rep}"] = mean(lambda r, b: r["metrics"][b][rep][reading])
        for rep in COMPOSITIONS:
            out["floor"][f"{reading}/{rep}"] = mean(lambda r, b: r["floor"][b][rep][reading])
            out["above_floor"][f"{reading}/{rep}"] = frac(lambda r, b: r["metrics"][b][rep][reading],
                                                          lambda r, b: r["floor"][b][rep][reading])
        for rep in REPS[1:]:
            out["wins"][f"{reading}/{rep}"] = frac(lambda r, b: r["metrics"][b]["joint"][reading],
                                                   lambda r, b: r["metrics"][b][rep][reading])
    unit = lambda get: S.units(runs, get)[1]  # noqa: E731
    out["baselines"] = {k: {reading: float(np.nanmean(unit(lambda r: _num(r["baselines"][k][reading]))))
                            for reading in ("knn_pred", "correctness_auc")} for k in ("knn_logits", "knn_last")}
    out["confidence"] = {k: (float(np.nanmean(unit(lambda r: r["confidence"][k]))),
                             float(np.nanstd(unit(lambda r: r["confidence"][k])))) for k in CONFIDENCE}
    out["geometric"] = {b: (float(np.nanmean(unit(lambda r: _num(r["metrics"][b]["joint"]["correctness_auc"])))),
                            float(np.nanstd(unit(lambda r: _num(r["metrics"][b]["joint"]["correctness_auc"])))))
                        for b in blocks}
    out["beyond_output"] = {b: {k: float(np.nanmean(unit(lambda r: _num(r["beyond_output"].get(b, {}).get(k)))))
                                for k in BEYOND} for b in blocks}
    return out


def _f(v, d=3) -> str:
    return "—" if v is None or not np.isfinite(v) else f"{v:.{d}f}".replace(".", ",")


def write_tables(summary: dict, path, title: str) -> None:
    blocks = summary["blocks"]
    head = "| | " + " | ".join(blocks) + " |"
    rule = "|---|" + "---|" * len(blocks)
    L = [f"# {title}\n",
         f"{summary['n_runs']} execuções ({len(summary['datasets'])} bases), alvo fixo. Unidade: a base (média "
         "entre sementes); com uma base só, a semente.\n"]
    for reading in READINGS:
        if all(not np.isfinite(v) for v in summary["mean"][f"{reading}/joint"][0]):
            continue
        L += [f"## {S.LABELS.get(reading, reading)}\n", head, rule]
        for rep in REPS:
            L.append(f"| {LABEL[rep]} | " + " | ".join(_f(v) for v in summary["mean"][f"{reading}/{rep}"][0]) + " |")
        for rep in COMPOSITIONS:
            L.append(f"| piso: {LABEL[rep]} | "
                     + " | ".join(_f(v) for v in summary["floor"][f"{reading}/{rep}"][0]) + " |")
        L += ["", "Fração das unidades em que a conjunta supera estritamente cada alternativa:\n", head, rule]
        for rep in REPS[1:]:
            L.append(f"| > {LABEL[rep]} | " + " | ".join(_f(v, 2) for v in summary["wins"][f"{reading}/{rep}"]) + " |")
        L += ["", "Fração das unidades acima do próprio piso:\n", head, rule]
        for rep in COMPOSITIONS:
            L.append(f"| {LABEL[rep]} | "
                     + " | ".join(_f(v, 2) for v in summary["above_floor"][f"{reading}/{rep}"]) + " |")
        L.append("")
    L += ["## Item (b): previsão do acerto (AUC)\n", "| sinal | AUC |", "|---|---|"]
    for b in blocks:
        m, s = summary["geometric"][b]
        L.append(f"| margem por k-vizinhos, conjunta em {b} | {_f(m)} ± {_f(s)} |")
    for k in CONFIDENCE:
        m, s = summary["confidence"][k]
        L.append(f"| {LABEL[k]} | {_f(m)} ± {_f(s)} |")
    L += ["", "## Item (c): vizinhança sem o método\n", "| referência | k-vizinhos | AUC do acerto |", "|---|---|---|"]
    for k in ("knn_logits", "knn_last"):
        v = summary["baselines"][k]
        L.append(f"| {LABEL[k]} | {_f(v['knn_pred'])} | {_f(v['correctness_auc'])} |")
    L += ["", "## Item (d): além da saída (AUC)\n",
          "Erros confiantes: só os objetos de softmax máximo acima da mediana. Combinada: regressão logística "
          "sobre [margem, logit do softmax], fora da dobra.\n",
          head, rule]
    for k, label in (("confident_margin", "margem, erros confiantes"), ("confident_softmax", "softmax, erros confiantes"),
                     ("combined", "margem + softmax")):
        L.append(f"| {label} | " + " | ".join(_f(summary["beyond_output"][b][k]) for b in blocks) + " |")
    L.append("| softmax máximo (amostra inteira) | " + " | ".join(_f(summary["confidence"]["softmax"][0])
                                                                  for _ in blocks) + " |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
