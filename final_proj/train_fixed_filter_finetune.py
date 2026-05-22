import argparse
import csv
import os
import random
from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from tqdm import tqdm

from train_cifar10 import UNetClassifier

from evaluate_fixed_filters import (
    FilteredClassifier,
    FixedBilateralFilter,
    BPDAMedianFilter,
    BPDABitDepthReduction,
    fgsm_attack,
    pgd_linf_attack,
    evaluate_clean,
    evaluate_attack,
)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sanitize_name(name):
    return (
        name.replace("/", "_")
        .replace(" ", "_")
        .replace(".", "p")
        .replace("=", "")
    )


def make_filter(filter_name):
    if filter_name == "median_k3_bpda":
        return BPDAMedianFilter(kernel_size=3)

    if filter_name == "median_k5_bpda":
        return BPDAMedianFilter(kernel_size=5)

    if filter_name == "bitdepth_5_bpda":
        return BPDABitDepthReduction(bits=5)

    if filter_name == "bitdepth_4_bpda":
        return BPDABitDepthReduction(bits=4)

    if filter_name == "bitdepth_3_bpda":
        return BPDABitDepthReduction(bits=3)

    if filter_name == "bilateral_k5_ss1.5_sc0.10":
        return FixedBilateralFilter(
            kernel_size=5,
            sigma_spatial=1.5,
            sigma_color=0.10,
        )

    if filter_name == "bilateral_k3_ss1.0_sc0.10":
        return FixedBilateralFilter(
            kernel_size=3,
            sigma_spatial=1.0,
            sigma_color=0.10,
        )

    if filter_name == "bilateral_k5_ss1.5_sc0.05":
        return FixedBilateralFilter(
            kernel_size=5,
            sigma_spatial=1.5,
            sigma_color=0.05,
        )

    raise ValueError(f"Unknown filter name: {filter_name}")


def load_unet_classifier(checkpoint_path, device):
    classifier = UNetClassifier(
        in_channels=3,
        num_classes=10,
        base_channels=64,
        dropout=0.1,
    )

    checkpoint = torch.load(checkpoint_path, map_location=device)

    if "classifier_state_dict" in checkpoint:
        state_dict = checkpoint["classifier_state_dict"]
    elif "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    classifier.load_state_dict(state_dict)
    classifier.to(device)

    return classifier


def build_loaders(
    batch_size,
    eval_batch_size,
    num_workers,
    max_train_samples=None,
    max_test_samples=None,
    seed=42,
):
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    train_dataset = torchvision.datasets.CIFAR10(
        root="./data",
        train=True,
        download=True,
        transform=train_transform,
    )

    test_dataset = torchvision.datasets.CIFAR10(
        root="./data",
        train=False,
        download=True,
        transform=test_transform,
    )

    if max_train_samples is not None:
        generator = torch.Generator().manual_seed(seed)
        indices = torch.randperm(
            len(train_dataset),
            generator=generator,
        )[:max_train_samples].tolist()

        train_dataset = torch.utils.data.Subset(
            train_dataset,
            indices,
        )

    if max_test_samples is not None:
        test_dataset = torch.utils.data.Subset(
            test_dataset,
            range(max_test_samples),
        )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, test_loader


def set_requires_grad(model, requires_grad):
    old_values = []

    for param in model.parameters():
        old_values.append(param.requires_grad)
        param.requires_grad_(requires_grad)

    return old_values


def restore_requires_grad(model, old_values):
    for param, old_value in zip(model.parameters(), old_values):
        param.requires_grad_(old_value)


def pgd_linf_attack_for_training(
    model,
    images,
    labels,
    epsilon=8 / 255,
    alpha=2 / 255,
    steps=5,
    random_start=True,
):
    """
    PGD attack for adversarial fine-tuning.

    Important:
    This attacks the full pipeline:

        fixed filter -> normalize -> classifier

    The model parameters are frozen while creating adversarial examples.
    """

    if steps <= 0:
        return images.detach()

    was_training = model.training

    model.eval()
    old_requires_grad = set_requires_grad(model, False)

    clean_images = images.detach()
    labels = labels.detach()

    if random_start:
        adv_images = clean_images + torch.empty_like(clean_images).uniform_(
            -epsilon,
            epsilon,
        )
        adv_images = adv_images.clamp(0.0, 1.0)
    else:
        adv_images = clean_images.clone().detach()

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
                adv_images - clean_images,
                min=-epsilon,
                max=epsilon,
            )

            adv_images = clean_images + perturbation
            adv_images = adv_images.clamp(0.0, 1.0)

        adv_images = adv_images.detach()

    restore_requires_grad(model, old_requires_grad)
    model.train(was_training)

    return adv_images.detach()


def train_one_epoch(
    model,
    train_loader,
    optimizer,
    device,
    epsilon,
    alpha,
    train_pgd_steps,
    clean_weight=1.0,
    adv_weight=1.0,
):
    model.train()

    total_loss = 0.0
    total_clean_correct = 0
    total_adv_correct = 0
    total_clean = 0
    total_adv = 0

    for clean_images, labels in tqdm(train_loader, desc="Train", leave=False):
        clean_images = clean_images.to(device)
        labels = labels.to(device)

        if train_pgd_steps > 0:
            adv_images = pgd_linf_attack_for_training(
                model=model,
                images=clean_images,
                labels=labels,
                epsilon=epsilon,
                alpha=alpha,
                steps=train_pgd_steps,
                random_start=True,
            )
        else:
            adv_images = None

        model.train()
        optimizer.zero_grad(set_to_none=True)

        clean_logits = model(clean_images)
        clean_loss = F.cross_entropy(clean_logits, labels)

        loss = clean_weight * clean_loss

        with torch.no_grad():
            clean_preds = clean_logits.argmax(dim=1)
            total_clean_correct += (clean_preds == labels).sum().item()
            total_clean += labels.size(0)

        if adv_images is not None:
            adv_logits = model(adv_images)
            adv_loss = F.cross_entropy(adv_logits, labels)

            loss = loss + adv_weight * adv_loss

            with torch.no_grad():
                adv_preds = adv_logits.argmax(dim=1)
                total_adv_correct += (adv_preds == labels).sum().item()
                total_adv += labels.size(0)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)

    avg_loss = total_loss / total_clean
    clean_train_acc = total_clean_correct / total_clean

    if total_adv > 0:
        adv_train_acc = total_adv_correct / total_adv
    else:
        adv_train_acc = None

    return avg_loss, clean_train_acc, adv_train_acc


def evaluate_full(
    model,
    test_loader,
    device,
    epsilon,
    alpha,
    eval_pgd_steps,
):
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
        attack_name=f"PGD-{eval_pgd_steps}",
        attack_fn=lambda m, x, y: pgd_linf_attack(
            model=m,
            images=x,
            labels=y,
            epsilon=epsilon,
            alpha=alpha,
            steps=eval_pgd_steps,
            random_start=True,
        ),
    )

    return clean_acc, fgsm_acc, pgd_acc


def fine_tune_one_filter(
    filter_name,
    args,
    train_loader,
    test_loader,
    device,
):
    print()
    print("=" * 100)
    print(f"Fine-tuning fixed-filter pipeline: {filter_name}")
    print("=" * 100)

    classifier = load_unet_classifier(
        checkpoint_path=args.checkpoint,
        device=device,
    )

    filter_module = make_filter(filter_name)

    model = FilteredClassifier(
        filter_module=filter_module,
        classifier=classifier,
    ).to(device)

    # The filter is fixed. Only the classifier is optimized.
    for param in model.filter.parameters():
        param.requires_grad_(False)

    optimizer = optim.AdamW(
        model.classifier.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
    )

    epsilon = args.epsilon / 255.0
    alpha = args.alpha / 255.0

    best_pgd_acc = -1.0
    best_row = None
    history = []

    safe_filter_name = sanitize_name(filter_name)

    checkpoint_path = os.path.join(
        args.output_dir,
        f"finetuned_{safe_filter_name}.pt",
    )

    for epoch in range(1, args.epochs + 1):
        if epoch <= args.warmup_epochs:
            current_train_pgd_steps = 0
        else:
            current_train_pgd_steps = args.train_pgd_steps

        train_loss, train_clean_acc, train_adv_acc = train_one_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            device=device,
            epsilon=epsilon,
            alpha=alpha,
            train_pgd_steps=current_train_pgd_steps,
            clean_weight=args.clean_weight,
            adv_weight=args.adv_weight,
        )

        scheduler.step()

        should_eval = (
            epoch == 1
            or epoch == args.epochs
            or epoch % args.eval_every == 0
        )

        row = {
            "filter": filter_name,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_clean_acc": train_clean_acc,
            "train_adv_acc": train_adv_acc,
            "train_pgd_steps": current_train_pgd_steps,
            "clean_acc": None,
            "fgsm_acc": None,
            f"pgd_{args.eval_pgd_steps}_acc": None,
        }

        if should_eval:
            clean_acc, fgsm_acc, pgd_acc = evaluate_full(
                model=model,
                test_loader=test_loader,
                device=device,
                epsilon=epsilon,
                alpha=alpha,
                eval_pgd_steps=args.eval_pgd_steps,
            )

            row["clean_acc"] = clean_acc
            row["fgsm_acc"] = fgsm_acc
            row[f"pgd_{args.eval_pgd_steps}_acc"] = pgd_acc

            print(
                f"[{filter_name}] "
                f"Epoch [{epoch:03d}/{args.epochs}] "
                f"Train Loss: {train_loss:.4f} "
                f"Train Clean Acc: {train_clean_acc * 100:.2f}% "
                f"Train Adv Acc: "
                f"{'N/A' if train_adv_acc is None else f'{train_adv_acc * 100:.2f}%'} | "
                f"Clean: {clean_acc * 100:.2f}% "
                f"FGSM: {fgsm_acc * 100:.2f}% "
                f"PGD-{args.eval_pgd_steps}: {pgd_acc * 100:.2f}%"
            )

            if pgd_acc > best_pgd_acc:
                best_pgd_acc = pgd_acc
                best_row = deepcopy(row)

                torch.save(
                    {
                        "filter_name": filter_name,
                        "epoch": epoch,

                        # Saved this way so evaluate_fixed_filters.py can load it
                        # as a normal U-Net classifier checkpoint.
                        "model_state_dict": model.classifier.state_dict(),

                        "classifier_state_dict": model.classifier.state_dict(),

                        "clean_acc": clean_acc,
                        "fgsm_acc": fgsm_acc,
                        f"pgd_{args.eval_pgd_steps}_acc": pgd_acc,

                        "epsilon": epsilon,
                        "alpha": alpha,
                        "train_pgd_steps": args.train_pgd_steps,
                        "eval_pgd_steps": args.eval_pgd_steps,
                        "warmup_epochs": args.warmup_epochs,
                    },
                    checkpoint_path,
                )

                print(
                    f"Saved best checkpoint for {filter_name}: "
                    f"{checkpoint_path}"
                )

        else:
            print(
                f"[{filter_name}] "
                f"Epoch [{epoch:03d}/{args.epochs}] "
                f"Train Loss: {train_loss:.4f} "
                f"Train Clean Acc: {train_clean_acc * 100:.2f}% "
                f"Train Adv Acc: "
                f"{'N/A' if train_adv_acc is None else f'{train_adv_acc * 100:.2f}%'}"
            )

        history.append(row)

    return history, best_row, checkpoint_path


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/unet_classifier_cifar10.pt",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="checkpoints/fixed_filter_finetuned",
    )

    parser.add_argument(
        "--filters",
        type=str,
        default=(
            "median_k3_bpda,"
            "bilateral_k5_ss1.5_sc0.10,"
            "bilateral_k3_ss1.0_sc0.10,"
            "bitdepth_5_bpda,"
            "bitdepth_4_bpda"
        ),
        help="Comma-separated list of filters to fine-tune.",
    )

    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--warmup-epochs", type=int, default=2)

    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=2)

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-4)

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

    parser.add_argument("--train-pgd-steps", type=int, default=5)
    parser.add_argument("--eval-pgd-steps", type=int, default=20)

    parser.add_argument("--clean-weight", type=float, default=1.0)
    parser.add_argument("--adv-weight", type=float, default=1.0)

    parser.add_argument("--eval-every", type=int, default=1)

    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="Optional subset for quick debugging.",
    )

    parser.add_argument(
        "--max-test-samples",
        type=int,
        default=None,
        help="Optional subset for quick debugging.",
    )

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--history-csv",
        type=str,
        default="fixed_filter_finetune_history.csv",
    )

    parser.add_argument(
        "--summary-csv",
        type=str,
        default="fixed_filter_finetune_summary.csv",
    )

    args = parser.parse_args()

    set_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)

    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, test_loader = build_loaders(
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
        max_train_samples=args.max_train_samples,
        max_test_samples=args.max_test_samples,
        seed=args.seed,
    )

    filter_names = [
        name.strip()
        for name in args.filters.split(",")
        if name.strip()
    ]

    all_history = []
    summary_rows = []

    for filter_name in filter_names:
        history, best_row, checkpoint_path = fine_tune_one_filter(
            filter_name=filter_name,
            args=args,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
        )

        all_history.extend(history)

        if best_row is not None:
            best_row = deepcopy(best_row)
            best_row["checkpoint_path"] = checkpoint_path
            summary_rows.append(best_row)

    if len(all_history) > 0:
        fieldnames = list(all_history[0].keys())

        with open(args.history_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_history)

        print(f"Saved history to: {args.history_csv}")

    if len(summary_rows) > 0:
        fieldnames = list(summary_rows[0].keys())

        with open(args.summary_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)

        print(f"Saved summary to: {args.summary_csv}")

        print()
        print("=" * 100)
        print("Best fine-tuned checkpoints")
        print("=" * 100)

        for row in summary_rows:
            pgd_key = f"pgd_{args.eval_pgd_steps}_acc"

            print(
                f"{row['filter']:35s} "
                f"epoch={row['epoch']:03d} "
                f"clean={row['clean_acc'] * 100:6.2f}% "
                f"fgsm={row['fgsm_acc'] * 100:6.2f}% "
                f"pgd-{args.eval_pgd_steps}={row[pgd_key] * 100:6.2f}% "
                f"ckpt={row['checkpoint_path']}"
            )


if __name__ == "__main__":
    main()