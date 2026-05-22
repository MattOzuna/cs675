import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from evaluate_fixed_filters import (
    Normalize,
    BPDAMedianFilter,
    FixedBilateralFilter,
)


class BinaryFilterGate(nn.Module):
    """
    Lightweight binary gate.

    It predicts one scalar logit per image.

        sigmoid(logit / temperature) = median weight
        1 - median weight              = bilateral weight
    """

    def __init__(
        self,
        in_channels=3,
        hidden_channels=64,
        initial_median_prob=0.5,
    ):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, hidden_channels, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )

        self.head = nn.Linear(hidden_channels, 1)

        nn.init.zeros_(self.head.weight)

        initial_median_prob = min(max(initial_median_prob, 1e-4), 1.0 - 1e-4)
        initial_logit = math.log(
            initial_median_prob / (1.0 - initial_median_prob)
        )

        nn.init.constant_(self.head.bias, initial_logit)

    def forward(self, x):
        logit = self.head(self.features(x)).squeeze(1)
        return logit


class AdaptiveMBPurifier(nn.Module):
    """
    Adaptive purifier over two fixed filters:

        0: median_k3_bpda
        1: bilateral_k3_ss1.0_sc0.10
    """

    def __init__(
        self,
        temperature=1.5,
        initial_median_prob=0.5,
    ):
        super().__init__()

        self.temperature = float(temperature)

        self.median = BPDAMedianFilter(kernel_size=3)

        self.bilateral = FixedBilateralFilter(
            kernel_size=3,
            sigma_spatial=1.0,
            sigma_color=0.10,
        )

        self.gate = BinaryFilterGate(
            in_channels=3,
            hidden_channels=64,
            initial_median_prob=initial_median_prob,
        )

        self.filter_names = [
            "median_k3_bpda",
            "bilateral_k3_ss1.0_sc0.10",
        ]

    def set_temperature(self, temperature):
        self.temperature = float(temperature)

    def forward(self, x, return_aux=False):
        median_x = self.median(x)
        bilateral_x = self.bilateral(x)

        gate_logit = self.gate(x)

        temperature = max(self.temperature, 1e-6)

        median_weight = torch.sigmoid(gate_logit / temperature)
        bilateral_weight = 1.0 - median_weight

        purified = (
            median_weight.view(-1, 1, 1, 1) * median_x
            + bilateral_weight.view(-1, 1, 1, 1) * bilateral_x
        )

        purified = purified.clamp(0.0, 1.0)

        gate_weights = torch.stack(
            [
                median_weight,
                bilateral_weight,
            ],
            dim=1,
        )

        if return_aux:
            aux = {
                "gate_logit": gate_logit,
                "gate_weights": gate_weights,
                "filter_names": self.filter_names,
                "median": median_x,
                "bilateral": bilateral_x,
                "purified": purified,
            }
            return purified, aux

        return purified


class AdaptiveMBClassifier(nn.Module):
    """
    Full defended classifier:

        image in [0, 1]
        -> adaptive median/bilateral purifier
        -> CIFAR-10 normalization
        -> U-Net classifier
        -> logits
    """

    def __init__(self, purifier, classifier):
        super().__init__()

        self.purifier = purifier
        self.normalize = Normalize()
        self.classifier = classifier

    def forward(self, x, return_aux=False):
        purified, aux = self.purifier(x, return_aux=True)

        normalized = self.normalize(purified)
        logits = self.classifier(normalized)

        if return_aux:
            return logits, aux

        return logits

    @torch.no_grad()
    def predict_proba(self, x):
        logits = self.forward(x)
        return F.softmax(logits, dim=1)