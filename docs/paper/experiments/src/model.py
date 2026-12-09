"""ResNet das bases de imagens (Subsecao `subsec:modelo`), com os blocos nomeados como pontos de sondagem.

`stem` e seis blocos basicos em tres estagios de larguras 64/128/256 (dois blocos cada, passo 2 na
entrada de cada estagio apos o primeiro), seguidos de pooling global e de uma camada linear. O
estado de cada bloco e a saida pos-ReLU do caminho residual, o tensor que o bloco seguinte le.
A convolucao de entrada tem passo 2 nas imagens de 64 e 128 pixeis e passo 1 no CIFAR-100, de modo
que o ultimo estagio opera sobre 8x8 posicoes na suite e no CIFAR-100 e 16x16 no Pet.

Cada bloco expoe `out_conv`, a convolucao cujos canais de saida sao o eixo do estado: os seus pesos
sao o W da fonte de parametros ativados (eq. `fonte_parametros`).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Stem(nn.Module):
    def __init__(self, c_in: int = 3, c_out: int = 64, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))

    @property
    def out_conv(self) -> nn.Conv2d:
        return self.conv


class BasicBlock(nn.Module):
    """Bloco residual de duas convolucoes, pos-ativado."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.act = nn.ReLU(inplace=False)
        if stride != 1 or c_in != c_out:
            self.shortcut = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm2d(c_out))
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return self.act(h + self.shortcut(x))

    @property
    def out_conv(self) -> nn.Conv2d:
        return self.conv2


class ResNet(nn.Module):
    """stem -> 3 estagios x 2 blocos (64/128/256) -> pooling global -> linear."""

    def __init__(self, n_classes: int, widths: tuple[int, ...] = (64, 128, 256), blocks_per_stage: int = 2,
                 stem_width: int = 64, stem_stride: int = 1) -> None:
        super().__init__()
        self.stem = Stem(3, stem_width, stem_stride)
        self._names = ["stem"]
        c_in, index = stem_width, 0
        for stage, width in enumerate(widths):
            for b in range(blocks_per_stage):
                index += 1
                setattr(self, f"b{index}", BasicBlock(c_in, width, 2 if (b == 0 and stage > 0) else 1))
                self._names.append(f"b{index}")
                c_in = width
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c_in, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for name in self._names:
            x = getattr(self, name)(x)
        return self.head(x)

    @property
    def block_names(self) -> list[str]:
        return list(self._names)

    def get_block(self, name: str) -> nn.Module:
        return getattr(self, name)


def make_resnet(n_classes: int, size: int) -> ResNet:
    return ResNet(n_classes, stem_stride=2 if size >= 64 else 1)
