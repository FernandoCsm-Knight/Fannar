"""Atribuicoes de referencia de P5 (o SHAP das arvores fica em `src/trees.py`).

  integrated_gradients  gradientes integrados (Sundararajan et al., 2017) da margem m = f_{c_j} − f_{c_i}
                        no caminho reto de x_i a x_j. Pela completude, Σ_f φ_f = m(x_j) − m(x_i), a
                        mesma variacao que o teste de trocas mede: e o teto do teste no MLP.
  gradxdelta            ∇m(x_i) · (x_j − x_i), a atribuicao de primeira ordem.
  lime_contrastive      LIME (Ribeiro et al., 2016) em regressao sobre uma margem em torno de x_i; cada
                        atributo e pontuado pela variacao prevista ao leva-lo ao valor de j.
  lime_usual            LIME de classificacao usual (atributos discretizados), so sobre a amostra i.
  kernelshap_*          SHAP (Lundberg & Lee, 2017) pelo KernelSHAP, para modelos sem TreeSHAP (o MLP): a
                        forma contrastiva com x_j como unico ponto de fundo (o baseline Shapley com j de
                        referencia) e a usual, com um resumo do treino como fundo.
  DiCE                  DiCE (Mothilal et al., 2020), metodo genetico, sobre um classificador do
                        scikit-learn: `dice_counterfactuals` gera os contrafactuais, e `dice_scores`
                        pontua cada atributo pela fracao dos contrafactuais que o alteram.
"""

from __future__ import annotations

import numpy as np
import torch



def integrated_gradients(model, xi, xj, ci: int, cj: int, device, steps: int = 64) -> np.ndarray:
    """φ_f = (x_{j,f} − x_{i,f}) ∫ ∂m/∂x_f (x_i + α(x_j − x_i)) dα, regra do ponto medio."""
    alphas = (torch.arange(steps, device=device, dtype=torch.float32) + 0.5) / steps
    a = torch.as_tensor(np.asarray(xi), dtype=torch.float32, device=device)
    b = torch.as_tensor(np.asarray(xj), dtype=torch.float32, device=device)
    path = (a + alphas[:, None] * (b - a)).requires_grad_(True)
    model.eval()
    logits = model(path)
    (logits[:, cj] - logits[:, ci]).sum().backward()
    return (path.grad.mean(0) * (b - a)).detach().cpu().numpy().astype(np.float64)


def gradxdelta(model, xi, xj, ci: int, cj: int, device) -> np.ndarray:
    x = torch.as_tensor(np.asarray(xi)[None], dtype=torch.float32, device=device).requires_grad_(True)
    model.eval()
    logits = model(x)
    (logits[0, cj] - logits[0, ci]).backward()
    return (x.grad[0].cpu().numpy() * (np.asarray(xj) - np.asarray(xi))).astype(np.float64)


def lime_explainer(X_train: np.ndarray, mode: str, seed: int, discretize: bool):
    from lime.lime_tabular import LimeTabularExplainer
    return LimeTabularExplainer(X_train, mode=mode, discretize_continuous=discretize, random_state=seed)


def lime_contrastive(explainer, margin_fn, xi, xj, num_samples: int) -> np.ndarray:
    """LIME em regressao sobre `margin_fn(X)` (por exemplo p_{c_j} − p_{c_i}), amostrando em torno de x_i.

    O modelo linear local da m ~ Σ_f w_f (x_f − x_{i,f})/σ_f; a variacao prevista de m ao levar cada
    atributo ao valor de j e w_f (x_{j,f} − x_{i,f})/σ_f, a pontuacao do atributo. `explainer` em modo
    de regressao e sem discretizacao.
    """
    exp = explainer.explain_instance(np.asarray(xi, dtype=float), margin_fn, num_features=len(xi),
                                     num_samples=num_samples)
    w = np.zeros(len(xi))
    # em regressao o LIME guarda os pesos do modelo linear ajustado na chave 1 de local_exp
    for feat, weight in exp.local_exp[1]:
        w[feat] = weight
    return w * (np.asarray(xj) - np.asarray(xi)) / explainer.scaler.scale_


def lime_usual(explainer, proba_fn, x, label: int, num_samples: int) -> np.ndarray:
    """Pesos do LIME de classificacao usual para a classe `label` (`explainer` com discretizacao)."""
    exp = explainer.explain_instance(np.asarray(x, dtype=float), proba_fn, labels=(int(label),),
                                     num_features=len(x), num_samples=num_samples)
    w = np.zeros(len(x))
    for feat, weight in exp.local_exp[int(label)]:
        w[feat] = weight
    return w


# --------------------------------------------------------------------------
# KernelSHAP (MLP)
# --------------------------------------------------------------------------


def kernelshap_contrastive(proba_fn, xi, xj, ci: int, cj: int, nsamples: int) -> np.ndarray:
    """SHAP de p_{c_j} − p_{c_i} em x_i com x_j como unico ponto de fundo, pelo KernelSHAP. Como no TreeSHAP
    das arvores, a pontuacao e −φ: quanto levar cada atributo ao valor de j aproxima a margem do valor de j."""
    import shap
    margin = lambda Z: (lambda P: P[:, cj] - P[:, ci])(proba_fn(Z))  # noqa: E731
    explainer = shap.KernelExplainer(margin, np.asarray(xj, dtype=np.float64)[None])
    sv = explainer.shap_values(np.asarray(xi, dtype=np.float64)[None], nsamples=nsamples, silent=True)
    return -np.asarray(sv, dtype=np.float64).reshape(-1)


def kernelshap_usual(explainer, x, ci: int, nsamples: int) -> np.ndarray:
    """SHAP usual da classe predita c_i de x; `explainer` e um KernelExplainer das probabilidades de todas
    as classes, com um resumo do treino como fundo."""
    sv = explainer.shap_values(np.asarray(x, dtype=np.float64)[None], nsamples=nsamples, silent=True)
    sv = np.asarray(sv, dtype=np.float64)
    if sv.ndim == 3:  # (1, F, Q) nas versoes recentes
        return sv[0, :, ci]
    return sv[ci][0]  # lista por classe nas antigas


class TorchClassifier:
    """O MLP com a interface do scikit-learn que o DiCE e o LIME esperam (predict, predict_proba)."""

    def __init__(self, model, device, batch: int = 8192) -> None:
        self.model, self.device, self.batch = model, device, batch

    @torch.no_grad()
    def predict_proba(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        out = [torch.softmax(self.model(torch.from_numpy(X[s:s + self.batch]).to(self.device)), 1).cpu().numpy()
               for s in range(0, len(X), self.batch)]
        return np.concatenate(out).astype(np.float64)

    def predict(self, X) -> np.ndarray:
        return self.predict_proba(X).argmax(1)


# --------------------------------------------------------------------------
# DiCE
# --------------------------------------------------------------------------


def build_dice(clf, X_train: np.ndarray, y_train: np.ndarray, seed: int, method: str = "genetic"):
    """(explicador, nomes das colunas) do DiCE para um classificador do scikit-learn. Exige `dice-ml`."""
    import dice_ml
    import dice_ml.explainer_interfaces.explainer_base as base
    import pandas as pd

    base.tqdm = lambda it, *a, **k: it  # o DiCE abre uma barra de progresso por consulta
    cols = [f"x{f}" for f in range(X_train.shape[1])]
    df = pd.DataFrame(X_train, columns=cols).assign(y=y_train)
    data = dice_ml.Data(dataframe=df, continuous_features=cols, outcome_name="y")
    model = dice_ml.Model(model=_Frame(clf, cols), backend="sklearn", model_type="classifier")
    np.random.seed(seed)
    return dice_ml.Dice(data, model, method=method), cols


class DiceTimeout(Exception):
    """A busca do DiCE passou do limite de tempo da consulta."""


_DICE_DEADLINE = [None]  # instante limite da consulta em curso (time.monotonic), ou None
DICE_TIMEOUTS = [0]  # consultas interrompidas pelo limite de tempo


def _check_deadline() -> None:
    import time
    if _DICE_DEADLINE[0] is not None and time.monotonic() > _DICE_DEADLINE[0]:
        raise DiceTimeout


class _Frame:
    """O classificador recebendo o DataFrame do DiCE (as colunas na ordem do treino). Cada avaliacao confere
    o limite de tempo da consulta: o algoritmo genetico do DiCE avalia o modelo a cada geracao."""

    def __init__(self, clf, cols) -> None:
        self.clf, self.cols = clf, cols

    def predict_proba(self, frame):
        _check_deadline()
        return self.clf.predict_proba(np.asarray(frame[self.cols], dtype=np.float32))

    def predict(self, frame):
        _check_deadline()
        return self.clf.predict(np.asarray(frame[self.cols], dtype=np.float32))


def dice_counterfactuals(dice, xi: np.ndarray, cj: int, total: int, vary=None, timeout: float | None = None) -> np.ndarray:
    """Os contrafactuais do DiCE para x_i na classe c_j: (k, F), vazio se nenhum foi achado.

    `vary` restringe os atributos que o DiCE pode alterar (os demais sao imutaveis). Com `timeout` (segundos),
    a busca que passa do limite conta como contrafactual nao encontrado (e soma em `DICE_TIMEOUTS`).
    """
    import time

    import pandas as pd

    explainer, cols = dice
    query = pd.DataFrame([np.asarray(xi, dtype=float)], columns=cols)
    kwargs = {} if vary is None else {"features_to_vary": [cols[f] for f in vary]}
    _DICE_DEADLINE[0] = None if timeout is None else time.monotonic() + timeout
    try:
        cfs = explainer.generate_counterfactuals(query, total_CFs=total, desired_class=int(cj), verbose=False, **kwargs)
        found = cfs.cf_examples_list[0].final_cfs_df
    except DiceTimeout:
        DICE_TIMEOUTS[0] += 1
        found = None
    except Exception:  # o DiCE levanta quando nao acha contrafactual  # noqa: BLE001
        found = None
    finally:
        _DICE_DEADLINE[0] = None
    if found is None or not len(found):
        return np.empty((0, len(xi)))
    return found[cols].to_numpy(dtype=float)


def dice_scores(cfs: np.ndarray, xi: np.ndarray, xj: np.ndarray) -> np.ndarray:
    """Fracao dos contrafactuais que altera cada atributo, restrita aos atributos em que x_i e x_j diferem
    (os demais vao para o fim: leva-los ao valor de j nao muda nada no teste de trocas)."""
    freq = np.zeros(len(xi))
    if len(cfs):
        freq = (np.abs(cfs - np.asarray(xi)[None]) > 1e-6).mean(0)
    return np.where(np.abs(np.asarray(xj) - np.asarray(xi)) > 1e-9, freq, -1.0)
