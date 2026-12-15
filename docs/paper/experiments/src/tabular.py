"""Receita do MLP tabular (Tabela `tab:hiperparametros`) e extracao das tres fontes.

Usada por todos os experimentos com o MLP (suite, ablacoes, pares, contrafactual), para que o
modelo de uma base e semente seja o mesmo em todos eles.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .data_tabular import load_tabular, split, standardize
from .mlp import ResidualMLP
from .sources import _param_source

RECIPE = {"width": 256, "blocks": 6, "epochs": 100, "patience": 15, "batch": 256, "lr": 1e-3,
          "weight_decay": 1e-4, "label_smoothing": 0.05}


def add_recipe_args(ap) -> None:
    for key, value in RECIPE.items():
        ap.add_argument(f"--{key.replace('_', '-')}", type=type(value), default=value)


def train(model, X_tr, y_tr, X_va, y_va, device, cfg, seed) -> tuple[float, int]:
    """Adam com parada antecipada pela acuracia de validacao; devolve a melhor e a epoca."""
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    crit = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    Xt, yt = torch.from_numpy(X_tr).to(device), torch.from_numpy(y_tr).to(device)
    Xv, yv = torch.from_numpy(X_va).to(device), torch.from_numpy(y_va).to(device)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, best_epoch, wait = -1.0, None, 0, 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        order = torch.randperm(len(Xt), generator=gen).to(device)
        for s in range(0, len(order), cfg.batch):
            idx = order[s : s + cfg.batch]
            if len(idx) < 2:  # BatchNorm precisa de mais de uma amostra
                continue
            opt.zero_grad(set_to_none=True)
            crit(model(Xt[idx]), yt[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            acc = float((model(Xv).argmax(1) == yv).float().mean())
        if acc > best:
            best, best_state, best_epoch, wait = acc, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            wait += 1
            if wait >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return best, best_epoch


@dataclass
class Prepared:
    """Uma base e uma semente: particao padronizada, MLP treinado e o mesmo MLP na inicializacao."""

    name: str
    seed: int
    X_tr: np.ndarray
    y_tr: np.ndarray
    X_va: np.ndarray
    y_va: np.ndarray
    X_te: np.ndarray
    y_te: np.ndarray
    n_classes: int
    model: torch.nn.Module
    untrained: torch.nn.Module
    val_acc: float
    epochs: int

    @torch.no_grad()
    def probs(self, X: np.ndarray, device) -> np.ndarray:
        return torch.softmax(self.model(torch.from_numpy(np.asarray(X, np.float32)).to(device)), 1).cpu().numpy()


def prepare(name: str, seed: int, cfg, device) -> Prepared:
    X, y = load_tabular(name)
    tr, va, te = split(y, seed)
    X_tr, X_va, X_te = standardize(X[tr], X[va], X[te])
    n_classes = int(y.max() + 1)
    torch.manual_seed(seed)
    model = ResidualMLP(X.shape[1], n_classes, cfg.width, cfg.blocks).to(device)
    untrained = copy.deepcopy(model).eval()  # os mesmos pesos iniciais: o piso so difere pelo treino
    val_acc, epochs = train(model, X_tr, y[tr], X_va, y[va], device, cfg, seed)
    return Prepared(name, seed, X_tr, y[tr], X_va, y[va], X_te, y[te], n_classes, model, untrained,
                    val_acc, epochs)


def contrastive_margin(logits: torch.Tensor, target: int) -> torch.Tensor:
    """m̄_c(x) = f_c(x) − (1/(Q−1)) Σ_{c'≠c} f_{c'}(x), eq. `margem`, com c fixo."""
    q = logits.shape[1]
    return logits[:, target] - (logits.sum(1) - logits[:, target]) / (q - 1)


def extract(model, X: np.ndarray, device: torch.device, target: int = 0, batch: int = 512) -> dict:
    """A, Ω e Wᵀh em cada bloco (formato (N, D, 1)), com a margem contrastiva da classe `target`."""
    blocks = model.block_names
    store: dict[str, torch.Tensor] = {}
    handles = []
    for b in blocks:
        def hook(_m, _i, out, b=b):
            out.retain_grad()
            store[b] = out
        handles.append(model.get_block(b).register_forward_hook(hook))
    weights = {b: model.get_block(b).out_conv.weight.detach() for b in blocks}
    acts, grads = {b: [] for b in blocks}, {b: [] for b in blocks}
    logits_all = []
    model.eval()
    try:
        for s in range(0, len(X), batch):
            store.clear()
            logits = model(torch.from_numpy(np.asarray(X[s : s + batch], np.float32)).to(device))
            model.zero_grad(set_to_none=True)
            contrastive_margin(logits, int(target)).sum().backward()
            for b in blocks:
                acts[b].append(store[b].detach())
                grads[b].append(store[b].grad.detach())
            logits_all.append(logits.detach().cpu().numpy())
    finally:
        for h in handles:
            h.remove()
        model.zero_grad(set_to_none=True)
    sources = {}
    for b in blocks:
        a = torch.cat(acts[b])[:, :, None]  # (N, C, 1): a posicao espacial e um ponto so
        g = torch.cat(grads[b])[:, :, None]
        sources[b] = {"activations": a.cpu().numpy().astype(np.float32),
                      "grads": g.cpu().numpy().astype(np.float32),
                      "params": _param_source(a, weights[b])}
    logits = np.concatenate(logits_all)
    return {"sources": sources, "logits": logits, "preds": logits.argmax(1)}


def joint_distances(model, X: np.ndarray, R: np.ndarray, device, target: int = 0, shift: float = 1.0,
                    blocks=None, keys=("params", "activations", "grads")) -> dict:
    """{bloco: (len(X), len(R))} distancias, na Gram conjunta do bloco, de cada linha de X a cada linha de R.

    Com k_l = (cos_l + s)/(1 + s) por fonte (eq. `componente`), d² = 2(1 − Π_l k_l): e a distancia da
    Gram conjunta a menos de uma escala global (a centragem nao muda distancias, e o traco so reescala).
    """
    rows = np.concatenate([R, X]).astype(np.float32)
    sources = extract(model, rows, device, target)["sources"]
    out = {}
    for b in (blocks or model.block_names):
        joint = np.ones((len(X), len(R)))
        for key in keys:
            u = sources[b][key].reshape(len(rows), -1).astype(np.float64)
            u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-300)
            joint *= (u[len(R):] @ u[: len(R)].T + shift) / (1.0 + shift)
        out[b] = np.sqrt(np.maximum(2.0 * (1.0 - joint), 0.0))
    return out


def representations(model, X: np.ndarray, device, block: str, target: int = 0,
                    keys=("params", "activations", "grads")) -> dict:
    """{fonte: (len(X), D)} as fontes do bloco, cada linha normalizada (as entradas do kernel cosseno)."""
    from .pairs import normalize_rows
    src = extract(model, np.asarray(X, np.float32), device, target)["sources"][block]
    return {k: normalize_rows(src[k].reshape(len(X), -1)) for k in keys}


def class_field(model, device, block: str, target: int, ref: dict, shift: float = 1.0):
    """x -> ∇_x k̄_c(x) (o campo, eq. `gradiente_contrafactual`), por diferenciacao automatica.

    k̄_c e a media, sobre as referencias de `ref` (fontes normalizadas dos objetos preditos c), do kernel
    produto das fontes de `ref` no bloco. Ω e ∂m̄/∂A, entao o campo pede a segunda derivada (create_graph).
    """
    model.eval()
    blk = model.get_block(block)
    W = blk.out_conv.weight.detach()
    ref_t = {k: torch.as_tensor(np.asarray(v.toarray() if hasattr(v, "toarray") else v, np.float64), device=device)
             for k, v in ref.items()}

    def field(x):
        xt = torch.tensor(np.asarray(x, np.float32)[None], device=device, requires_grad=True)
        store = {}
        h = blk.register_forward_hook(lambda _m, _i, o: store.__setitem__("a", o))
        try:
            logits = model(xt)
        finally:
            h.remove()
        a = store["a"].reshape(1, -1)
        u = {"activations": a, "params": torch.einsum("nc,cf->nf", a, W.reshape(a.shape[1], -1))}
        if "grads" in ref_t:
            u["grads"] = torch.autograd.grad(contrastive_margin(logits, int(target)).sum(), store["a"],
                                             create_graph=True)[0].reshape(1, -1)
        K = None
        for k in ref_t:
            v = u[k] / torch.clamp(u[k].norm(dim=1, keepdim=True), min=1e-30)
            c = (v.double() @ ref_t[k].T + shift) / (1.0 + shift)
            K = c if K is None else K * c
        out = torch.autograd.grad(K.mean(), xt)[0][0].double().cpu().numpy()
        model.zero_grad(set_to_none=True)
        return out
    return field


def margin_field(model, device, ci: int, cj: int):
    """x -> ∇_x (f_{c_j} − f_{c_i})(x): o campo da margem de saida (a variante guiada pela saida, como o NICE)."""
    model.eval()

    def field(x):
        xt = torch.tensor(np.asarray(x, np.float32)[None], device=device, requires_grad=True)
        z = model(xt)
        return torch.autograd.grad((z[:, cj] - z[:, ci]).sum(), xt)[0][0].double().cpu().numpy()
    return field


def predict_fn(model, device):
    @torch.no_grad()
    def predict(X):
        return model(torch.from_numpy(np.asarray(X, dtype=np.float32)).to(device)).argmax(1).cpu().numpy()
    return predict
