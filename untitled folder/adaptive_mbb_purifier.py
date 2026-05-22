import torch
import torch.nn as nn
import torch.nn.functional as F

from evaluate_fixed_filters import (
    Normalize,
    BPDAMedianFilter,
    FixedBilateralFilter,
    BPDABitDepthReduction,
)


class FilterGate(nn.Module):
    """
    Lightweight image-conditioned gate.

    Given an input image, predicts soft weights over:

        0: median_k3_bpda
        1: bilateral_k3_ss1.0_sc0.10
        2: bitdepth_4_bpda
    """

    def __init__(self, in_channels=3, hidden_channels=64, num_filters=3):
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

        self.head = nn.Linear(hidden_channels, num_filters)

        # Start from uniform filter selection.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        features = self.features(x)
        logits = self.head(features)
        return logits


class AdaptiveMBBPurifier(nn.Module):
    """
    Adaptive purifier over:

        M: median_k3_bpda
        B: bilateral_k3_ss1.0_sc0.10
        B: bitdepth_4_bpda

    The purifier computes all three candidate outputs, then learns a
    differentiable soft selection over them.
    """

    def __init__(self, temperature=1.0):
        super().__init__()

        self.temperature = temperature

        self.median = BPDAMedianFilter(kernel_size=3)

        self.bilateral = FixedBilateralFilter(
            kernel_size=3,
            sigma_spatial=1.0,
            sigma_color=0.10,
        )

        self.bitdepth = BPDABitDepthReduction(bits=4)

        self.gate = FilterGate(
            in_channels=3,
            hidden_channels=64,
            num_filters=3,
        )

        self.filter_names = [
            "median_k3_bpda",
            "bilateral_k3_ss1.0_sc0.10",
            "bitdepth_4_bpda",
        ]

    def set_temperature(self, temperature):
        self.temperature = float(temperature)

    def forward(self, x, return_aux=False):
        median_x = self.median(x)
        bilateral_x = self.bilateral(x)
        bitdepth_x = self.bitdepth(x)

        candidates = torch.stack(
            [
                median_x,
                bilateral_x,
                bitdepth_x,
            ],
            dim=1,
        )
        # candidates shape: [B, 3, C, H, W]

        gate_logits = self.gate(x)

        temperature = max(self.temperature, 1e-6)

        gate_weights = F.softmax(
            gate_logits / temperature,
            dim=1,
        )
        # gate_weights shape: [B, 3]

        purified = (
            candidates * gate_weights.view(-1, 3, 1, 1, 1)
        ).sum(dim=1)

        purified = purified.clamp(0.0, 1.0)

        if return_aux:
            aux = {
                "gate_logits": gate_logits,
                "gate_weights": gate_weights,
                "filter_names": self.filter_names,
                "median": median_x,
                "bilateral": bilateral_x,
                "bitdepth": bitdepth_x,
                "purified": purified,
            }
            return purified, aux

        return purified


class AdaptiveMBBClassifier(nn.Module):
    """
    Full defended classifier:

        image in [0, 1]
        -> adaptive MBB purifier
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