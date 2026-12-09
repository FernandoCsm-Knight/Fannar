# Experimentos do artigo

Implementação da instanciação do método (composição de Hadamard das Grams angulares deslocadas de A, Ω e W,
seguida de T_tr∘T_c) e dos experimentos da Seção de metodologia (`../sections/methodology.tex`). As
perguntas P1, P3, P5, P6 e P7 são as do artigo.

## Reproduzir do zero

```bash
python -m venv ../../../.venv
../../../.venv/Scripts/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
../../../.venv/Scripts/pip install -e "../../..[all]" scipy pandas seaborn scikit-learn openml shap lime dice-ml medmnist pyarrow
bash run_tabular.sh ../../../.venv/Scripts/python   # MLP: suíte, ablações, P5
bash run_images.sh  ../../../.venv/Scripts/python   # 16 bases de imagens, CIFAR-100, Pet
bash run_case.sh    ../../../.venv/Scripts/python   # árvore e floresta; termina com stats.py
```

Todos os scripts gravam `runs/<base>_s<semente>.json` e pulam o que já existe: interromper e rodar de novo
continua de onde parou. `stats.py` não treina nada; só lê esses JSONs.

## Dados

| bases | onde ficam |
|---|---|
| 15 tabulares do OpenML-CC18 (`src/data_tabular.py`) e HELOC | baixadas do OpenML na primeira execução |
| sintética (`--datasets synthetic`) | gerada; só os quatro primeiros atributos geram as classes (verdade de base de P5) |
| 10 do Meta-Album Extended | `$FANNAR_DATA/meta-album/<CÓDIGO>/labels.csv` (`FILE_NAME`, `CATEGORY`) e `images/`. Os zips de BTS, INS_2 e PLT_NET no OpenML estão truncados: a BTS usa as 64 391 imagens íntegras; INS_2 (IP102) e PLT_NET (Pl@ntNet-300K v1) são refeitas por `rebuild_meta_album.py` |
| 6 do MedMNIST | baixadas pelo pacote `medmnist` (64×64, divisão oficial) |
| atributos do AWA (P7) | `$FANNAR_DATA/AwA2/classes.txt` e `predicate-matrix-continuous.txt` |
| Oxford-IIIT Pet, CIFAR-100 | torchvision, em `$FANNAR_DATA` |

`FANNAR_DATA` tem como padrão `~/Desktop/torch/data`. As imagens redimensionadas para 64×64 ficam em cache
em `outputs/data/*.npz`.

## Scripts

| script | o que mede | saída |
|---|---|---|
| `tabular_suite.py` | P1 (kNN, AUC de γ, confusão suave), P3 (contenção, Ê_ratio com r = Q−1), P6 (datação bruta e sem tendência) no MLP, 15 bases × 3 sementes | `outputs/tabular_suite/` |
| `image_suite.py` | o mesmo nas 16 bases de imagens (ResNet), mais P7 nos atributos do AWA; `--datasets cifar100` (P7, superclasses) e `--datasets pets`, 8 sementes | `outputs/image_suite/`, `outputs/<base>_suite/` |
| `ablations.py` | composições, A/Ω/W isolados e as referências de P1 (MSP, margem dos logits, trust score, Mahalanobis, kNN nos logits e nas ativações da última camada) | `outputs/ablations/<família>/` |
| `tabular_differences.py` | P5, pares no MLP: o método contra \|Δx\|, ∇f·Δx, gradientes integrados (teto), aleatório e piso; precisão@4 na sintética | `outputs/tabular_differences/`, `outputs/synthetic_pairs/` |
| `mlp_counterfactual.py` | P5, Algoritmo do contrafactual (ganho pela derivada do kernel na representação, rumo ao centroide de c_j) contra sem Ω, fixo, saída (NICE) e aleatória | `outputs/mlp_counterfactual/` |
| `tree_case_study.py` | árvore e floresta: P1 e P6; P5 contra SHAP e LIME (contrastivos e usuais), DiCE, \|Δx\|, aleatório e piso | `outputs/tree_case/`, `outputs/tree_case_synthetic/` |
| `tree_rules.py` | HELOC: as regras da árvore (atributo e intervalo do limiar por nó de separação) recuperadas pelo 1º atributo do ranking, contra o método sem caminho, SHAP contrastivo, \|Δx\|, aleatória e piso | `outputs/tree_rules/` |
| `tree_counterfactual.py` | P5 nas árvores: o Algoritmo contra DiCE e Feature Tweaking, e contra o mínimo exato (F ≤ 24) | `outputs/tree_counterfactual/` |
| `pets_regions.py` | P5 no Pet: campo de energia e conjuntos de nível (uma semente por chamada) | `outputs/pets_regions/seed<s>/` |
| `pets_differences.py` | P5 no Pet: regiões que distinguem i de j (uma semente por chamada) | `outputs/pets_differences/seed<s>/` |
| `stats.py` | Wilcoxon + IC bootstrap com a base como unidade; Friedman/Nemenyi; Holm sobre blocos × modelos de cada afirmação; leituras de uma base só, descritivas por semente | `outputs/stats/` |

Os modelos de imagens são treinados sob demanda (`python -m src.train_images --dataset X --seed s` treina um
só) e guardados em `outputs/models/<base>/seed<s>.pt` com o estado inicial, que é o piso cruzado. Receita:
SGD Nesterov, one-cycle com máximo 0,05, 60 épocas (120 no Pet), recorte e espelhamento.

## Módulos (`src/`)

- **Método:** `kernels.py`, `geometry.py`, `sources.py` (A, Ω, W e a Gram conjunta, alvo fixo na classe 0),
  `spectral.py` (contenção, Ê_ratio), `sampling.py` (n = max(500, 10Q) com redistribuição entre classes).
- **Leituras:** `suite.py` (leituras, pisos, afirmações, relatório), `behaviour.py`, `ablation.py`, `report.py`.
- **P5:** `pairs.py` (seleção de pares, teste de trocas, contrafactual, mínimo exato), `attributions.py`
  (gradientes integrados, ∇f·Δx, LIME, DiCE), `trees.py` (geometria das árvores, TreeSHAP contrastivo,
  Feature Tweaking), `pixel_energy.py`, `level_sets.py`, `cross_pair.py`.
- **Modelos e dados:** `mlp.py` e `tabular.py` (MLP), `model.py` e `train_images.py` (ResNet),
  `data_tabular.py`, `data_images.py`, `data_pets.py`, `data_cifar.py`.
- **Figuras:** `theme.py` e `plots_*.py`.

## Cuidados

- **Alvo fixo.** Ω usa a margem da classe 0, não a da classe predita: com a predita, o gradiente carrega a
  própria predição e as leituras viram tautologia. No último bloco Ω fica constante, por isso o contrafactual
  do MLP usa o bloco `b3`.
- **Dimensão.** Contenção e Ê_ratio dependem de r; ele é fixado em Q − 1 em todas as representações.
- **Piso cruzado.** A mesma construção no modelo não treinado (redes) ou treinado com rótulos embaralhados
  (árvores), contra o comportamento do modelo treinado.
- **Degenerescência.** Representações sem geometria ficam indefinidas, não viram ruído.
