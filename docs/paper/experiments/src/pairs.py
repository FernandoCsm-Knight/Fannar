"""Utilitarios de P5 comuns ao MLP e as arvores: pares, rankings, teste de trocas e contrafactual.

  select_pairs         i classificada corretamente, j a mais proxima de i nos atributos (padronizados)
                       entre as que o modelo classifica de outra forma (um contrafactual observado);
  swap_rows            j, i e as F versoes de i com um atributo de j;
  pair_scores          w_f da leitura de pares (Equacao `eq:w_f`), a partir de um kernel qualquer;
  swap_area            teste de trocas: fracao em que i, com os k primeiros atributos do ranking levados
                       ao valor de j, passa a ser classificada como j, integrada sobre k/F;
  counterfactual       Algoritmo `alg:contrafactual` e as suas variantes;
  minimal_flip         contrafactual minimo exato: o menor subconjunto de atributos levados ao alvo que
                       muda a predicao, por enumeracao em ordem crescente de tamanho (para no primeiro
                       tamanho que muda; no pior caso, os 2^F subconjuntos).

Toda funcao recebe o modelo como `predict(X) -> classes` (e, no contrafactual, as representacoes das
fontes), de modo que serve igualmente a redes e a arvores.
"""

from __future__ import annotations

import time
from itertools import combinations

import numpy as np

STEPS = (0.25, 0.5, 0.75, 1.0)  # fracoes t do Algoritmo `alg:contrafactual`


def order_of(score: np.ndarray, rng) -> np.ndarray:
    """Ordem decrescente de `score`, com empates desfeitos ao acaso (nunca pelo indice)."""
    return np.lexsort((rng.random(len(score)), -np.asarray(score, dtype=float)))


def random_differing(xi: np.ndarray, xj: np.ndarray, rng) -> np.ndarray:
    """Pontuacao aleatoria entre os atributos que diferem; os iguais vao para o fim."""
    score = np.zeros(len(xi))
    differ = np.abs(xj - xi) > 1e-9
    score[differ] = 1.0 + rng.random(int(differ.sum()))
    return score


def select_pairs(preds: np.ndarray, y: np.ndarray, X_std: np.ndarray, rng, n: int,
                 source: np.ndarray | None = None, targets=None) -> list[tuple[int, int]]:
    """Pares (i, j). `source` restringe quem pode ser i; `targets(c_i)` as classes aceitas para j."""
    mask = (preds == y) if source is None else source
    cand_i = np.flatnonzero(mask)
    pairs = []
    for i in rng.choice(cand_i, size=min(n, len(cand_i)), replace=False):
        ok = preds != preds[i] if targets is None else np.isin(preds, targets(int(preds[i])))
        cand = np.flatnonzero(ok)
        if len(cand):
            pairs.append((int(i), int(cand[np.argmin(np.linalg.norm(X_std[cand] - X_std[i], axis=1))])))
    return pairs


def swap_rows(xi: np.ndarray, xj: np.ndarray) -> np.ndarray:
    F = len(xi)
    swapped = np.repeat(xi[None], F, axis=0)
    swapped[np.arange(F), np.arange(F)] = xj
    return np.concatenate([xj[None], xi[None], swapped])


def pair_scores(kern, xi: np.ndarray, xj: np.ndarray) -> dict:
    """{chave: w_f}, com `kern(X, Y) -> {chave: (len(X), len(Y))}` um kernel de diagonal 1.

    w(a, b; f) = k(a^(f←b), b) − k(a^(f←b), a) − k(a, b) + 1 e w_f = [w(x_i, x_j; f) + w(x_j, x_i; f)] / 2,
    com 2F + 2 avaliacoes do kernel.
    """
    ri, rj = swap_rows(xi, xj), swap_rows(xj, xi)  # [x_j, x_i, x_i^(f←j)], [x_i, x_j, x_j^(f←i)]
    Ki, Kj = kern(ri[1:], ri[:2]), kern(rj[2:], rj[:2])  # colunas: (x_j, x_i) e (x_i, x_j)
    out = {}
    for key, ki in Ki.items():
        kij = ki[0, 0]
        w_i = ki[1:, 0] - ki[1:, 1] - kij + 1.0
        w_j = Kj[key][:, 0] - Kj[key][:, 1] - kij + 1.0
        out[key] = 0.5 * (w_i + w_j)
    return out


def swap_curve(predict, xi, xj, cj: int, order: np.ndarray) -> np.ndarray:
    """Para k = 0..F: i com os k primeiros atributos de `order` levados ao valor de j e predita como c_j?"""
    F = len(xi)
    rank = np.empty(F, dtype=int)
    rank[order] = np.arange(F)
    batch = np.repeat(np.asarray(xi, dtype=np.float64)[None], F + 1, axis=0)
    for k in range(1, F + 1):
        take = rank < k
        batch[k, take] = xj[take]
    return (predict(batch) == cj).astype(float)


def area(curve: np.ndarray) -> float:
    """Area sob a curva de trocas, sobre a fracao k/F de atributos trocados."""
    x = np.linspace(0, 1, len(curve))
    return float(((curve[1:] + curve[:-1]) * 0.5 * np.diff(x)).sum())


def precision_at(order: np.ndarray, relevant: np.ndarray) -> float:
    """Fracao dos |relevant| primeiros do ranking que estao em `relevant`."""
    return float(np.isin(order[: len(relevant)], relevant).mean())


# --------------------------------------------------------------------------
# contrafactual
# --------------------------------------------------------------------------


def normalize_rows(U):
    """Linhas de U (densa ou esparsa) com norma 1; linhas nulas ficam nulas."""
    import scipy.sparse as sp
    if sp.issparse(U):
        norm = np.sqrt(np.asarray(U.multiply(U).sum(1)).ravel())
        return sp.diags(1.0 / np.maximum(norm, 1e-300)).dot(U).tocsr()
    U = np.asarray(U, dtype=np.float64)
    return U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-300)


def representation_gain(ux: dict, ucand: dict, uref: dict, shift: float = 1.0) -> np.ndarray:
    """Ganho de cada candidato pela derivada do kernel na representacao.

    k̄(u) = media sobre as referencias r de Π_l (⟨u_l, r_l⟩ + s)/(1 + s), com u_l a fonte l normalizada,
    e a referencia o centroide de c_j no espaco de representacao. O gradiente de k̄ em u(x) tem forma
    fechada, ∂k̄/∂u_l = media_r [Π_{m≠l} k_m(r)] r_l/(1 + s), e o ganho do candidato f e a sua projecao no
    deslocamento da representacao, Σ_l ⟨∂k̄/∂u_l, u_l(x^{(f)}) − u_l(x)⟩. O modelo so entra pelas
    representacoes (passagens para a frente); `ux` tem uma linha, `ucand` uma por candidato.
    """
    keys = list(ux)
    dense = lambda m: np.asarray(m.toarray() if hasattr(m, "toarray") else m, dtype=np.float64)  # noqa: E731
    comps = {k: (dense(uref[k] @ ux[k].T).ravel() + shift) / (1.0 + shift) for k in keys}
    gain = 0.0
    for k in keys:
        others = np.prod([comps[m] for m in keys if m != k], axis=0) if len(keys) > 1 else np.ones_like(comps[k])
        grad = dense(uref[k].T @ others).ravel() / (len(others) * (1.0 + shift))
        gain = gain + dense(ucand[k] @ grad).ravel() - float(dense(ux[k] @ grad).ravel()[0])
    return np.asarray(gain, dtype=np.float64)


def counterfactual(predict, xi, mu, cj: int, allowed, mode: str, rng, gain=None):
    """Algoritmo `alg:contrafactual` e variantes; devolve (x', atributos alterados em ordem, valido).

    `gain(x, candidatos)` pontua cada candidato (x com um atributo levado a μ_f); no Algoritmo, o ganho
    pela derivada do kernel na representacao (`representation_gain`); na variante guiada pela saida, o
    ganho na margem do modelo, como o NICE. `mode`:
      seq        em cada passo, o candidato de maior ganho, recalculado a partir do ponto atual;
      fixed      o mesmo ganho calculado uma unica vez, a partir de x_i;
      random     ordem aleatoria entre os atributos que diferem de μ.
    O atributo escolhido anda de x_f a μ_f nas fracoes t de STEPS; a primeira que muda a predicao para
    c_j encerra. Se nenhuma muda, o atributo fica em μ_f e o ranking segue a partir do novo ponto.
    """
    x = np.asarray(xi, dtype=np.float64).copy()
    remaining = [int(f) for f in allowed if abs(mu[f] - xi[f]) > 1e-9]

    def gains(x, feats):
        cand = np.repeat(x[None], len(feats), axis=0)
        cand[np.arange(len(feats)), feats] = mu[feats]
        return gain(x, cand)

    queue = None
    if mode == "fixed" and remaining:
        queue = [remaining[k] for k in order_of(gains(x, remaining), rng)]
    elif mode == "random":
        queue = [int(f) for f in rng.permutation(remaining)]
    changed = []
    while remaining:
        f = remaining[int(order_of(gains(x, remaining), rng)[0])] if queue is None else queue.pop(0)
        remaining.remove(f)
        changed.append(f)
        trial = np.repeat(x[None], len(STEPS), axis=0)
        trial[:, f] = x[f] + np.asarray(STEPS) * (mu[f] - x[f])
        hit = np.flatnonzero(predict(trial) == cj)
        if len(hit):
            return trial[hit[0]], changed, True
        x[f] = mu[f]
    return x, changed, False


def cf_metrics(x, xi, valid: bool, scale: np.ndarray, target_train: np.ndarray, seconds: float,
               evaluations: int | None = None) -> dict:
    """Validade, esparsidade, proximidade L1 e plausibilidade, nas unidades padronizadas por `scale`."""
    xs, xis = x / scale, xi / scale
    out = {"valid": bool(valid), "n_changed": int((np.abs(x - xi) > 1e-9).sum()),
           "l1": float(np.abs(xs - xis).sum()),
           "plausibility": float(np.min(np.linalg.norm(target_train / scale - xs[None], axis=1)))
           if len(target_train) else float("nan"),
           "seconds": float(seconds)}
    if evaluations is not None:
        out["evaluations"] = int(evaluations)
    return out


class CountingPredict:
    """Envolve `predict` contando as linhas avaliadas (o custo em avaliacoes do modelo)."""

    def __init__(self, predict) -> None:
        self.predict, self.calls = predict, 0

    def __call__(self, X):
        X = np.atleast_2d(X)
        self.calls += len(X)
        return self.predict(X)


def minimal_flip(predict, xi, target_x, cj: int, allowed, max_size: int | None = None,
                 batch: int = 1 << 15) -> int | None:
    """Menor numero de atributos de `allowed` levados de x_i a `target_x` que faz o modelo prever c_j.

    Enumera os subconjuntos por tamanho crescente e para no primeiro tamanho em que algum muda a
    predicao: e exato como a enumeracao dos 2^F subconjuntos, que so e percorrida inteira no pior caso.
    None se nem todos juntos mudam a predicao.
    """
    feats = [int(f) for f in allowed if abs(target_x[f] - xi[f]) > 1e-12]
    xi = np.asarray(xi, dtype=np.float64)
    for size in range(0, (max_size or len(feats)) + 1):
        buf = []
        for subset in combinations(feats, size):
            r = xi.copy()
            r[list(subset)] = target_x[list(subset)]
            buf.append(r)
            if len(buf) == batch:
                if (predict(np.stack(buf)) == cj).any():
                    return size
                buf = []
        if buf and (predict(np.stack(buf)) == cj).any():
            return size
    return None


def timed(fn, *a, **kw):
    t = time.perf_counter()
    out = fn(*a, **kw)
    return out, time.perf_counter() - t
