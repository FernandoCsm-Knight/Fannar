"""Instanciacao do metodo em arvores de decisao e florestas aleatorias (Subsecao `subsec:estudos_caso`).

Os blocos sao profundidades ℓ, e cada amostra tem tres fontes em cada profundidade (por arvore):

  caminho   indicador dos nos visitados ate ℓ;
  folga     (x_f − t)/σ_f em cada no interno ja atravessado (profundidade < ℓ): quanto falta para mudar
            de ramo;
  classes   a distribuicao de classes do no em que a amostra esta em ℓ (uma amostra cujo caminho
            termina antes de ℓ permanece na sua folha).

Numa floresta, cada fonte e a concatenacao das fontes das arvores: com o kernel linear, a Gram de cada
fonte e a soma das Grams das arvores. Os kernels, as transformacoes e a composicao sao os das redes:
cosseno deslocado para [0, 1] por fonte, produto de Hadamard e T_tr ∘ T_c.

Tambem aqui: o ajuste dos modelos (folha minima por validacao, piso com rotulos embaralhados), a
predicao truncada (a referencia de P6), a proximidade da floresta, o TreeSHAP contrastivo e usual, e os
contrafactual do Feature Tweaking (Tolomei et al., 2017).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from .kernels import apply_transform, project_psd

SOURCES = ("caminho", "folga", "classes")
MIN_LEAF = (1, 3, 10, 30, 50, 100)
N_BLOCKS = 7

# HELOC (FICO, 2018): classes e atributos que a pessoa nao muda por uma acao propria -- um escore externo,
# que e resultado e nao comportamento, e os que so dependem do tempo de historico
BAD, GOOD = 0, 1
IMMUTABLE = {"heloc": ("ExternalRiskEstimate", "MSinceOldestTradeOpen", "MSinceMostRecentTradeOpen", "AverageMInFile")}


def mutable_indices(name: str, features: list[str]) -> np.ndarray:
    frozen = IMMUTABLE.get(name, ())
    return np.array([k for k, f in enumerate(features) if f not in frozen])


def pair_rule(name: str, preds: np.ndarray, y: np.ndarray):
    """(quem pode ser i, classes aceitas para j): no HELOC, i corretamente Bad e j Good; nas demais, a regra
    das redes (i correto, j com outra predicao)."""
    if name == "heloc":
        return (preds == BAD) & (y == BAD), (lambda ci: np.array([GOOD]))
    return preds == y, None


# --------------------------------------------------------------------------
# modelos
# --------------------------------------------------------------------------


def make_model(kind: str, min_leaf: int, seed: int, F: int):
    if kind == "árvore":
        return DecisionTreeClassifier(min_samples_leaf=min_leaf, random_state=seed)
    return RandomForestClassifier(n_estimators=100, max_features="sqrt", min_samples_leaf=min_leaf,
                                  random_state=seed, n_jobs=-1)


def fit(kind: str, X_tr, y_tr, X_va, y_va, seed: int) -> tuple[object, object, int]:
    """(modelo, piso, folha minima): a folha minima de maior acuracia de validacao; o piso e o mesmo modelo
    treinado sobre os rotulos embaralhados."""
    best, best_leaf, best_model = -1.0, None, None
    for leaf in MIN_LEAF:
        m = make_model(kind, leaf, seed, X_tr.shape[1]).fit(X_tr, y_tr)
        acc = float((m.predict(X_va) == y_va).mean())
        if acc > best:
            best, best_leaf, best_model = acc, leaf, m
    shuffled = make_model(kind, best_leaf, seed, X_tr.shape[1]).fit(
        X_tr, np.random.default_rng(seed).permutation(y_tr))
    for m in (best_model, shuffled):  # paralelo so no treino: as consultas pequenas do P5 pagariam o despacho
        if hasattr(m, "n_jobs"):
            m.n_jobs = 1
    return best_model, shuffled, best_leaf


def estimators(model) -> list:
    return list(model.estimators_) if hasattr(model, "estimators_") else [model]


# --------------------------------------------------------------------------
# geometria
# --------------------------------------------------------------------------


class _Tree:
    def __init__(self, est) -> None:
        t = est.tree_
        self.est = est
        self.internal = t.children_left != -1
        self.feature = np.where(self.internal, t.feature, 0)
        self.threshold = t.threshold.astype(np.float64)
        v = t.value[:, 0, :]
        self.value = v / np.maximum(v.sum(1, keepdims=True), 1e-300)
        self.depth = np.zeros(t.node_count, dtype=int)
        for n in range(t.node_count):  # pre-ordem: o pai vem antes do filho
            for child in (t.children_left[n], t.children_right[n]):
                if child != -1:
                    self.depth[child] = self.depth[n] + 1

    def sources(self, X: np.ndarray, ell: int, scale: np.ndarray):
        P = self.est.decision_path(X.astype(np.float32)).tocsr().astype(np.float64)
        path = P.multiply(self.depth[None, :] <= ell).tocsr()
        crossed = P.multiply((self.depth < ell) & self.internal).tocoo()
        slack_vals = (X[crossed.row, self.feature[crossed.col]] - self.threshold[crossed.col]) / scale[self.feature[crossed.col]]
        slack = sp.csr_matrix((slack_vals, (crossed.row, crossed.col)), shape=P.shape)
        node = np.asarray(path.multiply(np.arange(P.shape[1])[None, :]).max(1).todense()).ravel().astype(int)
        return path, slack, self.value[node], node


class Geometry:
    """As tres fontes de uma arvore ou floresta por profundidade, e as Grams/distancias da composicao."""

    def __init__(self, model, scale: np.ndarray) -> None:
        self.model, self.scale = model, scale
        self.trees = [_Tree(e) for e in estimators(model)]
        self.max_depth = int(max(t.depth.max() for t in self.trees))

    def blocks(self) -> list[int]:
        """ℓ_b = ⌈bD/7⌉, b = 1..7 (sem repeticoes quando D < 7)."""
        return sorted({int(np.ceil(b * self.max_depth / N_BLOCKS)) for b in range(1, N_BLOCKS + 1)})

    def encode(self, X: np.ndarray, ell: int, only=SOURCES) -> dict:
        """{fonte: matriz (len(X), dimensao)} concatenando as arvores (esparsa no caminho e na folga)."""
        parts = {k: [] for k in only}
        for t in self.trees:
            path, slack, cls, _ = t.sources(X, ell, self.scale)
            for key, m in (("caminho", path), ("folga", slack), ("classes", cls)):
                if key in only:
                    parts[key].append(m)
        return {k: (sp.hstack(v).tocsr() if sp.issparse(v[0]) else np.hstack(v)) for k, v in parts.items()}

    @staticmethod
    def cos_from(EX: dict, EY: dict) -> dict:
        """Cosseno por fonte entre duas codificacoes; dois vetores nulos tem cosseno 1, um nulo e outro nao, 0."""
        out = {}
        for k in EX:
            mx, my = EX[k], EY[k]
            prod = mx @ my.T
            inner = prod.toarray() if sp.issparse(prod) else np.asarray(prod)
            sq = lambda m: np.asarray(m.multiply(m).sum(1)).ravel() if sp.issparse(m) else (m**2).sum(1)  # noqa: E731
            a, b = np.sqrt(sq(mx))[:, None], np.sqrt(sq(my))[None, :]
            cos = inner / np.maximum(a * b, 1e-300)
            zero_a, zero_b = a < 1e-12, b < 1e-12
            out[k] = np.clip(np.where(zero_a & zero_b, 1.0, np.where(zero_a | zero_b, 0.0, cos)), -1.0, 1.0)
        return out

    def cosines(self, X: np.ndarray, Y: np.ndarray, ell: int, only=SOURCES) -> dict:
        return self.cos_from(self.encode(X, ell, only), self.encode(Y, ell, only))

    @staticmethod
    def joint_distance(cos: dict, shift: float = 1.0) -> np.ndarray:
        joint = 1.0
        for c in cos.values():
            joint = joint * (c + shift) / (1.0 + shift)
        return np.sqrt(np.maximum(2.0 * (1.0 - joint), 0.0))

    def distances(self, X: np.ndarray, Y: np.ndarray, ell: int, only=SOURCES, shift: float = 1.0) -> np.ndarray:
        """Distancia na Gram conjunta entre as linhas de X e de Y, a menos de uma escala global."""
        return self.joint_distance(self.cosines(X, Y, ell, only), shift)

    def grams(self, X: np.ndarray, ell: int, shift: float = 1.0) -> dict:
        """Grams de cada fonte e a conjunta, transformadas (T_tr ∘ T_c), com as brutas em `_raw`."""
        comps = {k: (c + shift) / (1.0 + shift) for k, c in self.cosines(X, X, ell).items()}
        raw = np.prod(np.stack(list(comps.values())), 0)
        out = {k: apply_transform(project_psd(v), "trace_center") for k, v in comps.items()}
        out["joint"] = apply_transform(project_psd(raw), "trace_center")
        out["_raw"] = {**comps, "joint": raw}
        return out

    def leaf_gram(self, X: np.ndarray) -> np.ndarray:
        """Proximidade da floresta: fracao de arvores em que duas amostras caem na mesma folha."""
        leaves = np.stack([t.est.apply(X.astype(np.float32)) for t in self.trees], 1)
        return (leaves[:, None, :] == leaves[None, :, :]).mean(2)

    def truncated_predict(self, X: np.ndarray, ell: int) -> np.ndarray:
        """Predicao pela distribuicao de classes do no alcancado em ℓ (media entre as arvores)."""
        p = sum(t.sources(X, ell, self.scale)[2] for t in self.trees) / len(self.trees)
        return self.model.classes_[p.argmax(1)]


def split_node(tree: DecisionTreeClassifier, a: np.ndarray, b: np.ndarray):
    """No em que os caminhos de a e b se separam (None se caem na mesma folha). O sklearn numera os nos em
    pre-ordem, entao o ancestral comum mais profundo e o maior indice comum aos dois caminhos."""
    path = tree.decision_path(np.stack([a, b]).astype(np.float32))
    pa, pb = path[0].indices, path[1].indices
    node = int(np.intersect1d(pa, pb).max())
    return None if (node == pa[-1] and node == pb[-1]) else node


# --------------------------------------------------------------------------
# SHAP das arvores
# --------------------------------------------------------------------------


def _class_cols(sv: np.ndarray, n_rows: int) -> np.ndarray:
    """SHAP por classe, (n, F, K), qualquer que seja o formato da versao do `shap`."""
    sv = np.asarray(sv)
    if sv.ndim == 3 and sv.shape[0] == n_rows:
        return sv
    return np.moveaxis(sv, 0, -1)  # (K, n, F) nas versoes antigas


def treeshap_contrastive(model, xi, xj, ci: int, cj: int) -> np.ndarray:
    """SHAP intervencional exato de p_{c_j} − p_{c_i} em x_i, com x_j como unico ponto de fundo.

    Com um unico ponto de fundo, o TreeSHAP intervencional e o baseline Shapley com j de referencia
    (Sundararajan & Najmi, 2020), que atribui p(x_i) − p(x_j). A pontuacao e −φ: quanto levar cada
    atributo ao valor de j aproxima a margem do valor de j.
    """
    import shap
    explainer = shap.TreeExplainer(model, data=np.asarray(xj, dtype=np.float64)[None],
                                   feature_perturbation="interventional")
    sv = _class_cols(explainer.shap_values(np.asarray(xi, dtype=np.float64)[None], check_additivity=False), 1)[0]
    col = {c: k for k, c in enumerate(model.classes_)}
    return -(sv[:, col[cj]] - sv[:, col[ci]])


def treeshap_usual(explainer, x, ci: int, classes) -> np.ndarray:
    """SHAP usual da classe predita de x (fundo: amostra do treino)."""
    sv = _class_cols(explainer.shap_values(np.asarray(x, dtype=np.float64)[None], check_additivity=False), 1)[0]
    return sv[:, int(np.flatnonzero(classes == ci)[0])]


# --------------------------------------------------------------------------
# contrafactuais proprios de arvores
# --------------------------------------------------------------------------


def _leaf_constraints(est, target_col: int) -> list[list[tuple[int, float, bool]]]:
    """Para cada folha cuja classe majoritaria e a alvo: a lista (atributo, limiar, vai a esquerda)."""
    t = est.tree_
    out = []
    stack = [(0, [])]
    while stack:
        node, conds = stack.pop()
        if t.children_left[node] == -1:
            if int(np.argmax(t.value[node, 0])) == target_col:
                out.append(conds)
            continue
        f, thr = int(t.feature[node]), float(t.threshold[node])
        stack.append((t.children_left[node], conds + [(f, thr, True)]))
        stack.append((t.children_right[node], conds + [(f, thr, False)]))
    return out


def feature_tweaking(model, x, cj: int, scale: np.ndarray, eps: float = 1e-3, batch: int = 20000,
                     frozen: np.ndarray | None = None):
    """Feature Tweaking (Tolomei et al., 2017): para cada arvore e cada folha da classe alvo, o menor
    deslocamento de x que satisfaz o caminho da folha (cada limiar ultrapassado por eps·σ_f); dos candidatos
    que mudam a predicao do modelo, o de menor distancia L1 padronizada. Com `frozen`, as folhas cujo caminho
    exige alterar um atributo imutavel sao descartadas antes da escolha. (x', avaliacoes) ou (None, avaliacoes)."""
    col = int(np.flatnonzero(model.classes_ == cj)[0])
    cands = []
    for est in estimators(model):
        if est.predict(x[None].astype(np.float32))[0] == col if hasattr(model, "estimators_") else False:
            continue  # arvore da floresta que ja vota na classe alvo (os votos internos sao indices)
        for conds in _leaf_constraints(est, col):
            c = x.astype(np.float64).copy()
            for f, thr, left in conds:
                if left and c[f] > thr:
                    c[f] = thr - eps * scale[f]
                elif not left and c[f] <= thr:
                    c[f] = thr + eps * scale[f]
            cands.append(c)
    if not cands:
        return None, 0
    cands = np.unique(np.stack(cands), axis=0)
    if frozen is not None and len(frozen):
        cands = cands[~np.any(np.abs(cands[:, frozen] - x[None, frozen]) > 1e-9, axis=1)]
        if not len(cands):
            return None, 0
    best, best_cost = None, np.inf
    for s in range(0, len(cands), batch):
        part = cands[s : s + batch]
        ok = model.predict(part.astype(np.float32)) == cj
        if ok.any():
            cost = (np.abs(part[ok] - x[None]) / scale).sum(1)
            k = int(np.argmin(cost))
            if cost[k] < best_cost:
                best, best_cost = part[ok][k], cost[k]
    return best, len(cands)
