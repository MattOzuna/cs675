import argparse
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

from train_cifar10 import UNetClassifier


CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

CIFAR10_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
CIFAR10_STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


class Normalize(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", CIFAR10_MEAN)
        self.register_buffer("std", CIFAR10_STD)

    def forward(self, x):
        return (x - self.mean) / self.std


class PixelClassifier(torch.nn.Module):
    """
    Wrapper so PGD attacks pixel-space images in [0, 1],
    while the classifier still receives normalized images.
    """

    def __init__(self, classifier):
        super().__init__()
        self.normalize = Normalize()
        self.classifier = classifier

    def forward(self, x):
        x = self.normalize(x)
        return self.classifier(x)


def load_model(checkpoint_path, device):
    classifier = UNetClassifier(
        in_channels=3,
        num_classes=10,
        base_channels=64,
        dropout=0.1,
    )

    checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "classifier_state_dict" in checkpoint:
        state_dict = checkpoint["classifier_state_dict"]
    else:
        state_dict = checkpoint

    classifier.load_state_dict(state_dict)
    classifier.to(device)
    classifier.eval()

    model = PixelClassifier(classifier).to(device)
    model.eval()

    return model


def pgd_attack(
    model,
    image,
    label,
    epsilon=8 / 255,
    alpha=2 / 255,
    steps=20,
    random_start=True,
):
    """
    PGD L-infinity attack in pixel space.

    image shape: [1, 3, 32, 32]
    label shape: [1]
    """

    clean_image = image.detach()

    if random_start:
        adv_image = clean_image + torch.empty_like(clean_image).uniform_(
            -epsilon,
            epsilon,
        )
        adv_image = adv_image.clamp(0.0, 1.0)
    else:
        adv_image = clean_image.clone().detach()

    for _ in range(steps):
        adv_image.requires_grad_(True)

        logits = model(adv_image)
        loss = F.cross_entropy(logits, label)

        grad = torch.autograd.grad(
            loss,
            adv_image,
            only_inputs=True,
        )[0]

        with torch.no_grad():
            adv_image = adv_image + alpha * grad.sign()

            perturbation = torch.clamp(
                adv_image - clean_image,
                min=-epsilon,
                max=epsilon,
            )

            adv_image = clean_image + perturbation
            adv_image = adv_image.clamp(0.0, 1.0)

        adv_image = adv_image.detach()

    return adv_image


def tensor_to_image(x):
    """
    Converts tensor [1, 3, H, W] or [3, H, W] to numpy image [H, W, 3].
    """

    if x.dim() == 4:
        x = x.squeeze(0)

    x = x.detach().cpu()
    x = x.permute(1, 2, 0).numpy()

    return x


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/unet_classifier_cifar10.pt",
    )

    parser.add_argument(
        "--image-index",
        type=int,
        default=0,
        help="Index of CIFAR-10 test image to visualize.",
    )

    parser.add_argument("--epsilon", type=float, default=8.0)
    parser.add_argument("--alpha", type=float, default=2.0)
    parser.add_argument("--steps", type=int, default=20)

    parser.add_argument(
        "--output",
        type=str,
        default="pgd_cifar_visualization.png",
    )

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    epsilon = args.epsilon / 255.0
    alpha = args.alpha / 255.0

    model = load_model(args.checkpoint, device)

    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    test_dataset = torchvision.datasets.CIFAR10(
        root="./data",
        train=False,
        download=True,
        transform=transform,
    )

    image, label = test_dataset[args.image_index]

    image = image.unsqueeze(0).to(device)
    label = torch.tensor([label], device=device)

    with torch.no_grad():
        clean_logits = model(image)
        clean_pred = clean_logits.argmax(dim=1).item()

    adv_image = pgd_attack(
        model=model,
        image=image,
        label=label,
        epsilon=epsilon,
        alpha=alpha,
        steps=args.steps,
        random_start=True,
    )

    with torch.no_grad():
        adv_logits = model(adv_image)
        adv_pred = adv_logits.argmax(dim=1).item()

    perturbation = adv_image - image

    # Scale perturbation for visualization.
    # Without scaling, it is almost invisible.
    perturbation_vis = perturbation / (2 * epsilon) + 0.5
    perturbation_vis = perturbation_vis.clamp(0.0, 1.0)

    clean_np = tensor_to_image(image)
    adv_np = tensor_to_image(adv_image)
    perturb_np = tensor_to_image(perturbation_vis)

    true_class = CIFAR10_CLASSES[label.item()]
    clean_class = CIFAR10_CLASSES[clean_pred]
    adv_class = CIFAR10_CLASSES[adv_pred]

    print(f"True label:       {true_class}")
    print(f"Clean prediction: {clean_class}")
    print(f"PGD prediction:   {adv_class}")
    print(f"Epsilon:          {args.epsilon}/255")
    print(f"Alpha:            {args.alpha}/255")
    print(f"PGD steps:        {args.steps}")

    fig, axes = plt.subplots(1, 3, figsize=(10, 4))

    axes[0].imshow(clean_np)
    axes[0].set_title(
        f"Clean Image\nTrue: {true_class}\nPred: {clean_class}"
    )
    axes[0].axis("off")

    axes[1].imshow(perturb_np)
    axes[1].set_title("Perturbation\nscaled for visibility")
    axes[1].axis("off")

    axes[2].imshow(adv_np)
    axes[2].set_title(
        f"PGD Image\nPred: {adv_class}"
    )
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(args.output, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Saved visualization to: {args.output}")


if __name__ == "__main__":
    main()