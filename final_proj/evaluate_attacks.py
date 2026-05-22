import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

from baseline_cnn import UNetClassifier

CIFAR10_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
CIFAR10_STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


def clamp_normalized(x, device):
    mean = CIFAR10_MEAN.to(device)
    std = CIFAR10_STD.to(device)

    lower = (0.0 - mean) / std
    upper = (1.0 - mean) / std

    return torch.max(torch.min(x, upper), lower)


def fgsm_attack(model, images, labels, epsilon, criterion, device):
    images = images.clone().detach().to(device)
    labels = labels.to(device)

    images.requires_grad = True

    logits = model(images)
    loss = criterion(logits, labels)

    model.zero_grad()
    loss.backward()

    adv_images = images + epsilon * images.grad.sign()
    adv_images = clamp_normalized(adv_images, device)

    return adv_images.detach()


def pgd_attack(
    model,
    images,
    labels,
    epsilon,
    alpha,
    steps,
    criterion,
    device,
):
    clean_images = images.clone().detach().to(device)
    labels = labels.to(device)

    adv_images = clean_images + torch.empty_like(clean_images).uniform_(
        -epsilon,
        epsilon,
    )
    adv_images = clamp_normalized(adv_images, device)

    for _ in range(steps):
        adv_images.requires_grad = True

        logits = model(adv_images)
        loss = criterion(logits, labels)

        model.zero_grad()
        loss.backward()

        with torch.no_grad():
            adv_images = adv_images + alpha * adv_images.grad.sign()
            perturbation = torch.clamp(
                adv_images - clean_images,
                min=-epsilon,
                max=epsilon,
            )
            adv_images = clean_images + perturbation
            adv_images = clamp_normalized(adv_images, device)

    return adv_images.detach()


@torch.no_grad()
def accuracy(model, images, labels):
    logits = model(images)
    preds = logits.argmax(dim=1)
    return (preds == labels).sum().item()


def evaluate_clean(model, loader, device):
    model.eval()

    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        correct += accuracy(model, images, labels)
        total += labels.size(0)

    return correct / total


def evaluate_under_attack(model, loader, attack_fn, device):
    model.eval()

    criterion = nn.CrossEntropyLoss()
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        adv_images = attack_fn(model, images, labels, criterion, device)

        with torch.no_grad():
            correct += accuracy(model, adv_images, labels)
            total += labels.size(0)

    return correct / total


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2470, 0.2435, 0.2616),
        ),
    ])

    test_dataset = torchvision.datasets.CIFAR10(
        root="./data",
        train=False,
        download=True,
        transform=transform,
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=128,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    model = UNetClassifier(
        in_channels=3,
        num_classes=10,
        base_channels=64,
        dropout=0.1,
    ).to(device)

    checkpoint = torch.load(
        "checkpoints/unet_classifier_cifar10.pt",
        map_location=device,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Pixel-space eps = 8 / 255.
    # Since inputs are normalized, approximate normalized epsilon per channel.
    # A single conservative scalar is used here for simplicity.
    epsilon = 8 / 255 / 0.2470
    alpha = 2 / 255 / 0.2470

    clean_acc = evaluate_clean(model, test_loader, device)

    fgsm_acc = evaluate_under_attack(
        model,
        test_loader,
        lambda m, x, y, c, d: fgsm_attack(
            m,
            x,
            y,
            epsilon=epsilon,
            criterion=c,
            device=d,
        ),
        device,
    )

    pgd_acc = evaluate_under_attack(
        model,
        test_loader,
        lambda m, x, y, c, d: pgd_attack(
            m,
            x,
            y,
            epsilon=epsilon,
            alpha=alpha,
            steps=20,
            criterion=c,
            device=d,
        ),
        device,
    )

    print(f"Clean accuracy: {clean_acc * 100:.2f}%")
    print(f"FGSM accuracy:  {fgsm_acc * 100:.2f}%")
    print(f"PGD-20 accuracy:{pgd_acc * 100:.2f}%")


if __name__ == "__main__":
    main()