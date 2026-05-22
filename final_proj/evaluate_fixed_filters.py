import argparse
import csv
import os
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from tqdm import tqdm

from train_cifar10 import UNetClassifier


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


class Normalize(nn.Module):
    """
    Normalize pixel-space CIFAR-10 images from [0, 1]
    into the normalized space expected by the classifier.
    """

    def __init__(self, mean=CIFAR10_MEAN, std=CIFAR10_STD):
        super().__init__()

        mean = torch.tensor(mean).view(1, 3, 1, 1)
        std = torch.tensor(std).view(1, 3, 1, 1)

        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x):
        return (x - self.mean) / self.std


class FixedGaussianFilter(nn.Module):
    """
    Fixed differentiable Gaussian blur.

    The filter operates in pixel space [0, 1].
    """

    def __init__(self, channels=3, kernel_size=5, sigma=1.0):
        super().__init__()

        assert kernel_size % 2 == 1, "kernel_size must be odd."

        self.channels = channels
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2

        kernel = self._make_gaussian_kernel(kernel_size, sigma)
        self.register_buffer("kernel", kernel)

    @staticmethod
    def _make_gaussian_kernel(kernel_size, sigma):
        coords = torch.arange(kernel_size).float() - kernel_size // 2
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")

        kernel = torch.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
        kernel = kernel / kernel.sum()

        return kernel.view(1, 1, kernel_size, kernel_size)

    def forward(self, x):
        b, c, h, w = x.shape

        kernel = self.kernel.to(device=x.device, dtype=x.dtype)
        kernel = kernel.repeat(c, 1, 1, 1)

        x_padded = F.pad(
            x,
            pad=(self.padding, self.padding, self.padding, self.padding),
            mode="reflect",
        )

        out = F.conv2d(
            x_padded,
            kernel,
            padding=0,
            groups=c,
        )

        return out.clamp(0.0, 1.0)


class FixedBilateralFilter(nn.Module):
    """
    Fixed differentiable bilateral filter.

    Bilateral filtering combines:
    1. spatial proximity
    2. color/intensity similarity

    This implementation is differentiable with respect to the input,
    so FGSM and PGD can attack through it directly.
    """

    def __init__(
        self,
        kernel_size=5,
        sigma_spatial=1.5,
        sigma_color=0.1,
        eps=1e-8,
    ):
        super().__init__()

        assert kernel_size % 2 == 1, "kernel_size must be odd."

        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
        self.sigma_color = sigma_color
        self.eps = eps

        spatial_kernel = self._make_spatial_kernel(
            kernel_size=kernel_size,
            sigma_spatial=sigma_spatial,
        )

        self.register_buffer("spatial_kernel", spatial_kernel)

    @staticmethod
    def _make_spatial_kernel(kernel_size, sigma_spatial):
        coords = torch.arange(kernel_size).float() - kernel_size // 2
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")

        kernel = torch.exp(
            -(xx ** 2 + yy ** 2) / (2 * sigma_spatial ** 2)
        )

        kernel = kernel / kernel.sum()

        return kernel.view(1, 1, kernel_size * kernel_size, 1, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        k = self.kernel_size
        kk = k * k

        x_padded = F.pad(
            x,
            pad=(self.padding, self.padding, self.padding, self.padding),
            mode="reflect",
        )

        patches = F.unfold(
            x_padded,
            kernel_size=k,
            padding=0,
        )

        patches = patches.view(b, c, kk, h, w)

        center = x.view(b, c, 1, h, w)

        color_distance = ((patches - center) ** 2).mean(
            dim=1,
            keepdim=True,
        )

        color_kernel = torch.exp(
            -color_distance / (2 * self.sigma_color ** 2)
        )

        spatial_kernel = self.spatial_kernel.to(
            device=x.device,
            dtype=x.dtype,
        )

        weights = spatial_kernel * color_kernel
        weights = weights / (weights.sum(dim=2, keepdim=True) + self.eps)

        out = (weights * patches).sum(dim=2)

        return out.clamp(0.0, 1.0)


class FilteredClassifier(nn.Module):
    """
    Full evaluation model:

        pixel-space image
        -> fixed filter
        -> CIFAR-10 normalization
        -> trained U-Net classifier
        -> logits
    """

    def __init__(self, filter_module, classifier):
        super().__init__()

        self.filter = filter_module
        self.normalize = Normalize()
        self.classifier = classifier

    def forward(self, x):
        x = self.filter(x)
        x = self.normalize(x)
        logits = self.classifier(x)
        return logits

class BPDAMedianFilterFn(torch.autograd.Function):
    """
    Median filter with BPDA-style backward pass.

    Forward:
        true median filtering

    Backward:
        identity gradient approximation

    This avoids treating the median operation as a gradient-blocking defense.
    """

    @staticmethod
    def forward(ctx, x, kernel_size):
        assert kernel_size % 2 == 1, "kernel_size must be odd."

        padding = kernel_size // 2
        b, c, h, w = x.shape

        x_padded = F.pad(
            x,
            pad=(padding, padding, padding, padding),
            mode="reflect",
        )

        patches = F.unfold(
            x_padded,
            kernel_size=kernel_size,
            padding=0,
        )

        patches = patches.view(
            b,
            c,
            kernel_size * kernel_size,
            h,
            w,
        )

        out = patches.median(dim=2).values

        return out.clamp(0.0, 1.0)

    @staticmethod
    def backward(ctx, grad_output):
        # BPDA / straight-through approximation.
        return grad_output, None


class BPDAMedianFilter(nn.Module):
    def __init__(self, kernel_size=3):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd."
        self.kernel_size = kernel_size

    def forward(self, x):
        return BPDAMedianFilterFn.apply(x, self.kernel_size)


class BPDABitDepthReductionFn(torch.autograd.Function):
    """
    Bit-depth reduction with straight-through backward pass.

    Forward:
        quantize pixels to a smaller number of levels

    Backward:
        identity gradient approximation
    """

    @staticmethod
    def forward(ctx, x, bits):
        levels = 2 ** bits
        out = torch.round(x * (levels - 1)) / (levels - 1)
        return out.clamp(0.0, 1.0)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


class BPDABitDepthReduction(nn.Module):
    def __init__(self, bits=5):
        super().__init__()
        assert 1 <= bits <= 8, "bits should be between 1 and 8."
        self.bits = bits

    def forward(self, x):
        return BPDABitDepthReductionFn.apply(x, self.bits)


def freeze_model(model):
    for param in model.parameters():
        param.requires_grad_(False)


def fgsm_attack(
    model,
    images,
    labels,
    epsilon=8 / 255,
):
    """
    FGSM attack in pixel space.

    Attacks the full model:
        filter -> normalize -> classifier
    """

    images = images.detach()
    labels = labels.detach()

    adv_images = images.clone().detach()
    adv_images.requires_grad_(True)

    logits = model(adv_images)
    loss = F.cross_entropy(logits, labels)

    grad = torch.autograd.grad(
        loss,
        adv_images,
        only_inputs=True,
    )[0]

    with torch.no_grad():
        adv_images = adv_images + epsilon * grad.sign()

        perturbation = torch.clamp(
            adv_images - images,
            min=-epsilon,
            max=epsilon,
        )

        adv_images = images + perturbation
        adv_images = adv_images.clamp(0.0, 1.0)

    return adv_images.detach()


def pgd_linf_attack(
    model,
    images,
    labels,
    epsilon=8 / 255,
    alpha=2 / 255,
    steps=20,
    random_start=True,
):
    """
    PGD L-infinity attack in pixel space.

    Attacks the full model:
        filter -> normalize -> classifier
    """

    images = images.detach()
    labels = labels.detach()

    if random_start:
        adv_images = images + torch.empty_like(images).uniform_(
            -epsilon,
            epsilon,
        )
        adv_images = adv_images.clamp(0.0, 1.0)
    else:
        adv_images = images.clone().detach()

    for _ in range(steps):
        adv_images.requires_grad_(True)

        logits = model(adv_images)
        loss = F.cross_entropy(logits, labels)

        grad = torch.autograd.grad(
            loss,
            adv_images,
            only_inputs=True,
        )[0]

        with torch.no_grad():
            adv_images = adv_images + alpha * grad.sign()

            perturbation = torch.clamp(
                adv_images - images,
                min=-epsilon,
                max=epsilon,
            )

            adv_images = images + perturbation
            adv_images = adv_images.clamp(0.0, 1.0)

        adv_images = adv_images.detach()

    return adv_images.detach()


@torch.no_grad()
def evaluate_clean(model, data_loader, device):
    model.eval()

    correct = 0
    total = 0

    for images, labels in tqdm(data_loader, desc="Clean", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        preds = logits.argmax(dim=1)

        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return correct / total


def evaluate_attack(model, data_loader, device, attack_name, attack_fn):
    model.eval()

    correct = 0
    total = 0

    for images, labels in tqdm(data_loader, desc=attack_name, leave=False):
        images = images.to(device)
        labels = labels.to(device)

        adv_images = attack_fn(model, images, labels)

        with torch.no_grad():
            logits = model(adv_images)
            preds = logits.argmax(dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return correct / total


def load_unet_classifier(checkpoint_path, device):
    classifier = UNetClassifier(
        in_channels=3,
        num_classes=10,
        base_channels=64,
        dropout=0.1,
    )

    checkpoint = torch.load(checkpoint_path, map_location=device)

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    classifier.load_state_dict(state_dict)
    classifier.to(device)
    classifier.eval()

    return classifier


def build_test_loader(batch_size, num_workers, max_samples=None):
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    test_dataset = torchvision.datasets.CIFAR10(
        root="./data",
        train=False,
        download=True,
        transform=transform,
    )

    if max_samples is not None:
        test_dataset = torch.utils.data.Subset(
            test_dataset,
            range(max_samples),
        )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return test_loader


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/unet_classifier_cifar10.pt",
    )

    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)

    parser.add_argument(
        "--epsilon",
        type=float,
        default=8.0,
        help="L-inf epsilon in pixel values, e.g. 8 means 8/255.",
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=2.0,
        help="PGD step size in pixel values, e.g. 2 means 2/255.",
    )

    parser.add_argument("--pgd-steps", type=int, default=20)

    parser.add_argument("--gaussian-kernel-size", type=int, default=5)
    parser.add_argument("--gaussian-sigma", type=float, default=1.0)

    parser.add_argument("--bilateral-kernel-size", type=int, default=5)
    parser.add_argument("--bilateral-sigma-spatial", type=float, default=1.5)
    parser.add_argument("--bilateral-sigma-color", type=float, default=0.1)

    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Use a subset for quick debugging. Default uses full test set.",
    )

    parser.add_argument(
        "--output-csv",
        type=str,
        default="fixed_filter_results.csv",
    )

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    epsilon = args.epsilon / 255.0
    alpha = args.alpha / 255.0

    print(f"epsilon: {args.epsilon}/255 = {epsilon:.6f}")
    print(f"alpha:   {args.alpha}/255 = {alpha:.6f}")
    print(f"PGD steps: {args.pgd_steps}")

    test_loader = build_test_loader(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_samples=args.max_samples,
    )

    classifier = load_unet_classifier(
        checkpoint_path=args.checkpoint,
        device=device,
    )

    filters = OrderedDict()

    filters["identity"] = nn.Identity()

    # Weaker Gaussian sweep.
    # Your k5 sigma=1.0 result is useful, but too destructive.
    filters["gaussian_k3_s0.3"] = FixedGaussianFilter(
        channels=3,
        kernel_size=3,
        sigma=0.3,
    )

    filters["gaussian_k3_s0.5"] = FixedGaussianFilter(
        channels=3,
        kernel_size=3,
        sigma=0.5,
    )

    filters["gaussian_k3_s0.75"] = FixedGaussianFilter(
        channels=3,
        kernel_size=3,
        sigma=0.75,
    )

    filters["gaussian_k5_s0.5"] = FixedGaussianFilter(
        channels=3,
        kernel_size=5,
        sigma=0.5,
    )

    filters["gaussian_k5_s1.0"] = FixedGaussianFilter(
        channels=3,
        kernel_size=5,
        sigma=1.0,
    )

    # Bilateral sweep.
    # sigma_color controls how much smoothing happens across intensity/color changes.
    filters["bilateral_k3_ss1.0_sc0.05"] = FixedBilateralFilter(
        kernel_size=3,
        sigma_spatial=1.0,
        sigma_color=0.05,
    )

    filters["bilateral_k3_ss1.0_sc0.10"] = FixedBilateralFilter(
        kernel_size=3,
        sigma_spatial=1.0,
        sigma_color=0.10,
    )

    filters["bilateral_k5_ss1.5_sc0.05"] = FixedBilateralFilter(
        kernel_size=5,
        sigma_spatial=1.5,
        sigma_color=0.05,
    )

    filters["bilateral_k5_ss1.5_sc0.10"] = FixedBilateralFilter(
        kernel_size=5,
        sigma_spatial=1.5,
        sigma_color=0.10,
    )

    filters["bilateral_k5_ss1.5_sc0.20"] = FixedBilateralFilter(
        kernel_size=5,
        sigma_spatial=1.5,
        sigma_color=0.20,
    )

    # Nonlinear smoothing baselines with BPDA.
    filters["median_k3_bpda"] = BPDAMedianFilter(kernel_size=3)

    filters["median_k5_bpda"] = BPDAMedianFilter(kernel_size=5)

    # Feature-squeezing-style baselines with BPDA.
    filters["bitdepth_5_bpda"] = BPDABitDepthReduction(bits=5)

    filters["bitdepth_4_bpda"] = BPDABitDepthReduction(bits=4)

    results = []

    for filter_name, filter_module in filters.items():
        print()
        print("=" * 80)
        print(f"Evaluating filter: {filter_name}")
        print("=" * 80)

        model = FilteredClassifier(
            filter_module=filter_module,
            classifier=classifier,
        ).to(device)

        model.eval()
        freeze_model(model)

        clean_acc = evaluate_clean(
            model=model,
            data_loader=test_loader,
            device=device,
        )

        fgsm_acc = evaluate_attack(
            model=model,
            data_loader=test_loader,
            device=device,
            attack_name="FGSM",
            attack_fn=lambda m, x, y: fgsm_attack(
                model=m,
                images=x,
                labels=y,
                epsilon=epsilon,
            ),
        )

        pgd_acc = evaluate_attack(
            model=model,
            data_loader=test_loader,
            device=device,
            attack_name=f"PGD-{args.pgd_steps}",
            attack_fn=lambda m, x, y: pgd_linf_attack(
                model=m,
                images=x,
                labels=y,
                epsilon=epsilon,
                alpha=alpha,
                steps=args.pgd_steps,
                random_start=True,
            ),
        )

        row = {
            "filter": filter_name,
            "clean_acc": clean_acc,
            "fgsm_acc": fgsm_acc,
            f"pgd_{args.pgd_steps}_acc": pgd_acc,
            "epsilon": epsilon,
            "alpha": alpha,
            "pgd_steps": args.pgd_steps,
        }

        results.append(row)

        print(f"Clean accuracy:    {clean_acc * 100:.2f}%")
        print(f"FGSM accuracy:     {fgsm_acc * 100:.2f}%")
        print(f"PGD-{args.pgd_steps} accuracy: {pgd_acc * 100:.2f}%")

    print()
    print("=" * 80)
    print("Summary")
    print("=" * 80)

    header = f"{'Filter':40s} {'Clean':>10s} {'FGSM':>10s} {f'PGD-{args.pgd_steps}':>10s}"
    print(header)
    print("-" * len(header))

    for row in results:
        print(
            f"{row['filter']:40s} "
            f"{row['clean_acc'] * 100:9.2f}% "
            f"{row['fgsm_acc'] * 100:9.2f}% "
            f"{row[f'pgd_{args.pgd_steps}_acc'] * 100:9.2f}%"
        )

    with open(args.output_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys()),
        )
        writer.writeheader()
        writer.writerows(results)

    print()
    print(f"Saved results to: {args.output_csv}")


if __name__ == "__main__":
    main()