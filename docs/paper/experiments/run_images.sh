#!/usr/bin/env bash
# Experimentos de imagens do artigo, do zero. Os modelos sao treinados sob demanda (60 epocas; 120 no Pet)
# e guardados em outputs/models/<base>/seed<s>.pt; as execucoes seguintes os reaproveitam.
# Dados em $FANNAR_DATA (padrao ~/Desktop/torch/data): meta-album/<CODIGO>/, AwA2/, Pet e CIFAR-100
# do torchvision; MedMNIST baixado pelo pacote `medmnist`.
# Uso (de dentro de experiments/):  bash run_images.sh [python]
set -euo pipefail
PY="${1:-python}"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8

step() { echo; echo "=== $(date '+%H:%M:%S') $*"; "$PY" "$@"; }

step image_suite.py                                        # P1, P3, P6, P7 (AWA): 16 bases x 3 sementes
step image_suite.py --datasets cifar100                    # P7 (superclasses), 8 sementes
step image_suite.py --datasets pets                        # P1, P3, P6 no Pet, 8 sementes
step ablations.py --family images                          # composicoes, isolados e referencias de P1
step ablations.py --family images --datasets cifar100
for s in 0 1 2 3 4 5 6 7; do
    step pets_regions.py --seed "$s"                       # P5: regioes
    step pets_differences.py --seed "$s"                   # P5: diferencas entre pares
done
echo; echo "=== $(date '+%H:%M:%S') imagens concluido"
