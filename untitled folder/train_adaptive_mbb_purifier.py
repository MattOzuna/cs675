import argparse
import csv
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from tqdm import tqdm

from train_cifar10 import UNetClassifier
from adaptive_mbb_purifier import AdaptiveMBBPurifier, AdaptiveMBBClassifier


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_unet_classifier(checkpoint_path, device):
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

    # Remove DataParallel prefix if present.
    if all(key.startswith("module.") for key in state_dict.keys()):
        state_dict = {
            key[len("module."):]: value
            for key, value in state_dict.items()
        }

    # Only strip "classifier." if this is clearly a wrapped model checkpoint,
    # e.g. AdaptiveMBBClassifier.state_dict(), whose classifier keys look like:
    #
    # classifier.enc1.block.0.weight
    # classifier.enc2.conv.block.0.weight
    # classifier.classifier.2.weight
    #
    # Do NOT strip for a plain UNetClassifier checkpoint, which legitimately has:
    #
    # classifier.2.weight
    # classifier.2.bias
    has_wrapper_keys = any(
        key.startswith("purifier.") or key.startswith("normalize.")
        for key in state_dict.keys()
    )

    if has_wrapper_keys:
        state_dict = {
            key[len("classifier."):]: value
            for key, value in state_dict.items()
            if key.startswith("classifier.")
        }

    # Safety check: reject checkpoints that only contain the final linear head.
    if set(state_dict.keys()) == {"2.weight", "2.bias"}:
        raise RuntimeError(
            "The checkpoint only contains the final classification head "
            "('2.weight', '2.bias'), not the full UNetClassifier. "
            "Use checkpoints/unet_classifier_cifar10.pt or a fine-tuned "
            "checkpoint that saved the full U-Net state_dict."
        )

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
    # Important:
    # Do not normalize here.
    # The purifier operates in pixel space [0, 1].
    # Normalization happens inside AdaptiveMBBClassifier.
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


def pgd_linf_attack_pixels(
    model,
    images,
    labels,
    epsilon=8 / 255,
    alpha=2 / 255,
    steps=20,
    random_start=True,
    freeze_model_params=True,
):
    """
    Adaptive PGD attack in pixel space.

    This attacks the full model:

        adaptive purifier -> normalize -> classifier

    The median and bit-depth branches use BPDA-style gradients from
    your filter definitions.
    """

    if steps <= 0:
        return images.detach()

    was_training = model.training
    model.eval()

    old_requires_grad = None

    if freeze_model_params:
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

    if freeze_model_params:
        restore_requires_grad(model, old_requires_grad)

    model.train(was_training)

    return adv_images.detach()


def fgsm_linf_attack_pixels(
    model,
    images,
    labels,
    epsilon=8 / 255,
):
    return pgd_linf_attack_pixels(
        model=model,
        images=images,
        labels=labels,
        epsilon=epsilon,
        alpha=epsilon,
        steps=1,
        random_start=False,
        freeze_model_params=True,
    )


def temperature_schedule(epoch, epochs, start_temperature, end_temperature):
    if epochs <= 1:
        return end_temperature

    t = (epoch - 1) / (epochs - 1)

    return start_temperature + t * (end_temperature - start_temperature)


def format_gate(gate_values):
    return (
        f"median={gate_values[0] * 100:.1f}% "
        f"bilateral={gate_values[1] * 100:.1f}% "
        f"bitdepth={gate_values[2] * 100:.1f}%"
    )


def gate_to_row(prefix, gate_values):
    return {
        f"{prefix}_gate_median": float(gate_values[0]),
        f"{prefix}_gate_bilateral": float(gate_values[1]),
        f"{prefix}_gate_bitdepth": float(gate_values[2]),
    }

def parse_gate_prior(gate_prior_text):
    values = [float(x.strip()) for x in gate_prior_text.split(",")]

    if len(values) != 3:
        raise ValueError(
            "--gate-prior must contain exactly three comma-separated values: "
            "median,bilateral,bitdepth"
        )

    total = sum(values)

    if total <= 0:
        raise ValueError("--gate-prior values must sum to a positive number.")

    values = [v / total for v in values]

    return values


def compute_gate_regularization(
    gate_weights,
    gate_prior,
    balance_weight,
    entropy_weight,
):
    """
    gate_weights shape: [B, 3]

    Gate order:
        0: median
        1: bilateral
        2: bitdepth
    """

    eps = 1e-8

    prior = torch.tensor(
        gate_prior,
        device=gate_weights.device,
        dtype=gate_weights.dtype,
    )

    mean_gate = gate_weights.mean(dim=0)

    # Penalize collapse of the batch-average gate distribution.
    balance_loss = ((mean_gate - prior) ** 2).sum()

    # Encourage each sample's gate to stay non-degenerate.
    # This is subtracted because we minimize the final loss.
    entropy = -(
        gate_weights * torch.log(gate_weights + eps)
    ).sum(dim=1).mean()

    gate_reg_loss = (
        balance_weight * balance_loss
        - entropy_weight * entropy
    )

    return gate_reg_loss, balance_loss.detach(), entropy.detach(), mean_gate.detach()


def compute_branch_and_oracle_losses(
    model,
    aux,
    labels,
    gate_weights,
    oracle_temperature,
):
    """
    Computes two auxiliary losses.

    1. branch_ce:
       Trains the shared classifier to classify each branch output directly.

    2. gate_oracle_loss:
       Softly teaches the gate to prefer the branch with lower current
       classification loss for each image.

    Branch order:
        0: median
        1: bilateral
        2: bitdepth
    """

    eps = 1e-8
    batch_size = labels.size(0)

    branch_images = torch.cat(
        [
            aux["median"],
            aux["bilateral"],
            aux["bitdepth"],
        ],
        dim=0,
    )

    branch_labels = labels.repeat(3)

    branch_logits = model.classifier(
        model.normalize(branch_images)
    )

    branch_losses_flat = F.cross_entropy(
        branch_logits,
        branch_labels,
        reduction="none",
    )

    branch_losses = branch_losses_flat.view(
        3,
        batch_size,
    ).transpose(0, 1)
    # Shape: [B, 3]

    branch_ce = branch_losses.mean()

    with torch.no_grad():
        oracle_weights = F.softmax(
            -branch_losses / oracle_temperature,
            dim=1,
        )

    gate_oracle_loss = -(
        oracle_weights * torch.log(gate_weights + eps)
    ).sum(dim=1).mean()

    oracle_mean = oracle_weights.mean(dim=0).detach()

    return branch_ce, gate_oracle_loss, oracle_mean

def train_one_epoch(
    model,
    train_loader,
    optimizer,
    device,
    epsilon,
    alpha,
    train_pgd_steps,
    epoch,
    args,
    gate_prior,
):
    model.train()

    total_loss = 0.0

    clean_correct = 0
    adv_correct = 0
    clean_total = 0
    adv_total = 0

    gate_sum = torch.zeros(3, device=device)
    oracle_gate_sum = torch.zeros(3, device=device)
    gate_count = 0
    oracle_gate_count = 0

    # Strong anti-collapse pressure early, weaker later.
    if args.gate_reg_decay_epochs <= 0:
        gate_reg_scale = args.gate_reg_final_scale
    else:
        progress = min(
            1.0,
            max(0.0, (epoch - 1) / args.gate_reg_decay_epochs),
        )

        gate_reg_scale = (
            1.0 - progress
        ) + progress * args.gate_reg_final_scale

    current_balance_weight = args.gate_balance_weight * gate_reg_scale
    current_entropy_weight = args.gate_entropy_weight * gate_reg_scale

    for clean_images, labels in tqdm(train_loader, desc="Train", leave=False):
        clean_images = clean_images.to(device)
        labels = labels.to(device)

        if train_pgd_steps > 0:
            adv_images = pgd_linf_attack_pixels(
                model=model,
                images=clean_images,
                labels=labels,
                epsilon=epsilon,
                alpha=alpha,
                steps=train_pgd_steps,
                random_start=True,
                freeze_model_params=True,
            )

            mixed_images = torch.cat(
                [clean_images, adv_images],
                dim=0,
            )

            mixed_labels = torch.cat(
                [labels, labels],
                dim=0,
            )
        else:
            adv_images = None
            mixed_images = clean_images
            mixed_labels = labels

        model.train()
        optimizer.zero_grad(set_to_none=True)

        logits, aux = model(
            mixed_images,
            return_aux=True,
        )

        main_ce = F.cross_entropy(
            logits,
            mixed_labels,
        )

        gate_weights = aux["gate_weights"]

        gate_reg_loss, balance_loss, entropy, mean_gate = compute_gate_regularization(
            gate_weights=gate_weights,
            gate_prior=gate_prior,
            balance_weight=current_balance_weight,
            entropy_weight=current_entropy_weight,
        )

        if args.branch_loss_weight > 0 or args.gate_oracle_weight > 0:
            branch_ce, gate_oracle_loss, oracle_mean = compute_branch_and_oracle_losses(
                model=model,
                aux=aux,
                labels=mixed_labels,
                gate_weights=gate_weights,
                oracle_temperature=args.gate_oracle_temperature,
            )
        else:
            branch_ce = logits.new_tensor(0.0)
            gate_oracle_loss = logits.new_tensor(0.0)
            oracle_mean = torch.zeros(3, device=device)

        loss = (
            main_ce
            + args.branch_loss_weight * branch_ce
            + args.gate_oracle_weight * gate_oracle_loss
            + gate_reg_loss
        )

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)

        with torch.no_grad():
            total_loss += loss.item() * mixed_labels.size(0)

            clean_logits = logits[:batch_size]
            clean_preds = clean_logits.argmax(dim=1)

            clean_correct += (clean_preds == labels).sum().item()
            clean_total += batch_size

            if adv_images is not None:
                adv_logits = logits[batch_size:]
                adv_preds = adv_logits.argmax(dim=1)

                adv_correct += (adv_preds == labels).sum().item()
                adv_total += batch_size

            gate_sum += gate_weights.sum(dim=0)
            gate_count += gate_weights.size(0)

            oracle_gate_sum += oracle_mean * mixed_labels.size(0)
            oracle_gate_count += mixed_labels.size(0)

    avg_loss = total_loss / max(clean_total + adv_total, 1)
    clean_acc = clean_correct / max(clean_total, 1)

    if adv_total > 0:
        adv_acc = adv_correct / adv_total
    else:
        adv_acc = None

    avg_gate = gate_sum / gate_count

    if oracle_gate_count > 0:
        avg_oracle_gate = oracle_gate_sum / oracle_gate_count
    else:
        avg_oracle_gate = torch.zeros(3, device=device)

    return (
        avg_loss,
        clean_acc,
        adv_acc,
        avg_gate.detach().cpu(),
        avg_oracle_gate.detach().cpu(),
    )


@torch.no_grad()
def evaluate_clean(model, test_loader, device):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    gate_sum = torch.zeros(3, device=device)
    gate_count = 0

    for images, labels in tqdm(test_loader, desc="Clean eval", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        logits, aux = model(images, return_aux=True)
        loss = F.cross_entropy(logits, labels, reduction="sum")

        preds = logits.argmax(dim=1)

        total_loss += loss.item()
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        gate_sum += aux["gate_weights"].sum(dim=0)
        gate_count += aux["gate_weights"].size(0)

    avg_loss = total_loss / total
    avg_acc = correct / total
    avg_gate = gate_sum / gate_count

    return avg_loss, avg_acc, avg_gate.detach().cpu()


def evaluate_under_attack(
    model,
    test_loader,
    device,
    attack_name,
    attack_fn,
):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    gate_sum = torch.zeros(3, device=device)
    gate_count = 0

    for images, labels in tqdm(test_loader, desc=attack_name, leave=False):
        images = images.to(device)
        labels = labels.to(device)

        adv_images = attack_fn(model, images, labels)

        with torch.no_grad():
            logits, aux = model(adv_images, return_aux=True)
            loss = F.cross_entropy(logits, labels, reduction="sum")

            preds = logits.argmax(dim=1)

            total_loss += loss.item()
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            gate_sum += aux["gate_weights"].sum(dim=0)
            gate_count += aux["gate_weights"].size(0)

    avg_loss = total_loss / total
    avg_acc = correct / total
    avg_gate = gate_sum / gate_count

    return avg_loss, avg_acc, avg_gate.detach().cpu()


def evaluate_full(
    model,
    test_loader,
    device,
    epsilon,
    alpha,
    eval_pgd_steps,
):
    clean_loss, clean_acc, clean_gate = evaluate_clean(
        model=model,
        test_loader=test_loader,
        device=device,
    )

    fgsm_loss, fgsm_acc, fgsm_gate = evaluate_under_attack(
        model=model,
        test_loader=test_loader,
        device=device,
        attack_name="FGSM eval",
        attack_fn=lambda m, x, y: fgsm_linf_attack_pixels(
            model=m,
            images=x,
            labels=y,
            epsilon=epsilon,
        ),
    )

    pgd_loss, pgd_acc, pgd_gate = evaluate_under_attack(
        model=model,
        test_loader=test_loader,
        device=device,
        attack_name=f"PGD-{eval_pgd_steps} eval",
        attack_fn=lambda m, x, y: pgd_linf_attack_pixels(
            model=m,
            images=x,
            labels=y,
            epsilon=epsilon,
            alpha=alpha,
            steps=eval_pgd_steps,
            random_start=True,
            freeze_model_params=True,
        ),
    )

    return {
        "clean_loss": clean_loss,
        "clean_acc": clean_acc,
        "fgsm_loss": fgsm_loss,
        "fgsm_acc": fgsm_acc,
        f"pgd_{eval_pgd_steps}_loss": pgd_loss,
        f"pgd_{eval_pgd_steps}_acc": pgd_acc,
        "clean_gate": clean_gate,
        "fgsm_gate": fgsm_gate,
        "pgd_gate": pgd_gate,
    }


def write_csv(path, rows):
    if len(rows) == 0:
        return

    fieldnames = sorted(
        {
            key
            for row in rows
            for key in row.keys()
        }
    )

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)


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
        default="checkpoints/adaptive_mbb",
    )

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--warmup-epochs", type=int, default=2)

    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=2)

    parser.add_argument("--gate-lr", type=float, default=1e-3)
    parser.add_argument("--classifier-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-4)

    parser.add_argument(
        "--epsilon",
        type=float,
        default=8.0,
        help="L-inf epsilon in pixel values. 8 means 8/255.",
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=2.0,
        help="PGD step size in pixel values. 2 means 2/255.",
    )

    parser.add_argument("--train-pgd-steps", type=int, default=5)
    parser.add_argument("--eval-pgd-steps", type=int, default=20)

    parser.add_argument("--start-temperature", type=float, default=3.0)
    parser.add_argument("--end-temperature", type=float, default=1.5)

    parser.add_argument("--eval-every", type=int, default=1)

    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--history-csv",
        type=str,
        default="adaptive_mbb_history.csv",
    )

    parser.add_argument(
        "--branch-loss-weight",
        type=float,
        default=0.30,
        help="Auxiliary CE loss weight for individual median/bilateral/bitdepth branches.",
    )

    parser.add_argument(
        "--gate-oracle-weight",
        type=float,
        default=0.30,
        help="Soft supervision weight encouraging the gate to choose low-loss branches.",
    )

    parser.add_argument(
        "--gate-oracle-temperature",
        type=float,
        default=0.50,
        help="Temperature for converting per-branch losses into soft oracle weights.",
    )

    parser.add_argument(
        "--gate-balance-weight",
        type=float,
        default=0.50,
        help="Weight for penalizing batch-average gate collapse.",
    )

    parser.add_argument(
        "--gate-entropy-weight",
        type=float,
        default=0.02,
        help="Weight for encouraging per-sample gate entropy.",
    )

    parser.add_argument(
        "--gate-reg-decay-epochs",
        type=int,
        default=10,
        help="Number of epochs over which anti-collapse regularization decays.",
    )

    parser.add_argument(
        "--gate-reg-final-scale",
        type=float,
        default=0.25,
        help="Final scale for anti-collapse regularization after decay.",
    )

    parser.add_argument(
        "--gate-prior",
        type=str,
        default="0.40,0.25,0.35",
        help=(
            "Target average gate distribution in order: "
            "median,bilateral,bitdepth. "
            "Example: 0.40,0.25,0.35"
        ),
    )
    

    args = parser.parse_args()
    

    set_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    gate_prior = parse_gate_prior(args.gate_prior)
    print(
        "Gate prior [median, bilateral, bitdepth]: "
        f"{gate_prior}"
    )

    epsilon = args.epsilon / 255.0
    alpha = args.alpha / 255.0

    print(f"epsilon: {args.epsilon}/255 = {epsilon:.6f}")
    print(f"alpha:   {args.alpha}/255 = {alpha:.6f}")
    print(f"train PGD steps: {args.train_pgd_steps}")
    print(f"eval PGD steps:  {args.eval_pgd_steps}")

    train_loader, test_loader = build_loaders(
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
        max_train_samples=args.max_train_samples,
        max_test_samples=args.max_test_samples,
        seed=args.seed,
    )

    classifier = load_unet_classifier(
        checkpoint_path=args.checkpoint,
        device=device,
    )

    purifier = AdaptiveMBBPurifier(
        temperature=args.start_temperature,
    )

    model = AdaptiveMBBClassifier(
        purifier=purifier,
        classifier=classifier,
    ).to(device)

    optimizer = optim.AdamW(
        [
            {
                "params": model.purifier.gate.parameters(),
                "lr": args.gate_lr,
            },
            {
                "params": model.classifier.parameters(),
                "lr": args.classifier_lr,
            },
        ],
        weight_decay=args.weight_decay,
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
    )

    history = []

    best_pgd_acc = -1.0
    best_checkpoint_path = os.path.join(
        args.output_dir,
        "adaptive_mbb_best.pt",
    )

    latest_checkpoint_path = os.path.join(
        args.output_dir,
        "adaptive_mbb_latest.pt",
    )

    pgd_key = f"pgd_{args.eval_pgd_steps}_acc"

    for epoch in range(1, args.epochs + 1):
        temperature = temperature_schedule(
            epoch=epoch,
            epochs=args.epochs,
            start_temperature=args.start_temperature,
            end_temperature=args.end_temperature,
        )

        model.purifier.set_temperature(temperature)

        if epoch <= args.warmup_epochs:
            current_train_pgd_steps = 0
        else:
            current_train_pgd_steps = args.train_pgd_steps

        (
            train_loss,
            train_clean_acc,
            train_adv_acc,
            train_gate,
            train_oracle_gate,
        ) = train_one_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            device=device,
            epsilon=epsilon,
            alpha=alpha,
            train_pgd_steps=current_train_pgd_steps,
            epoch=epoch,
            args=args,
            gate_prior=gate_prior,
        )

        scheduler.step()

        row = {
            "epoch": epoch,
            "temperature": temperature,
            "train_pgd_steps": current_train_pgd_steps,
            "train_loss": train_loss,
            "train_clean_acc": train_clean_acc,
            "train_adv_acc": train_adv_acc,
        }

        row.update(gate_to_row("train", train_gate))

        should_eval = (
            epoch == 1
            or epoch == args.epochs
            or epoch % args.eval_every == 0
        )

        if should_eval:
            eval_metrics = evaluate_full(
                model=model,
                test_loader=test_loader,
                device=device,
                epsilon=epsilon,
                alpha=alpha,
                eval_pgd_steps=args.eval_pgd_steps,
            )

            row["clean_loss"] = eval_metrics["clean_loss"]
            row["clean_acc"] = eval_metrics["clean_acc"]
            row["fgsm_loss"] = eval_metrics["fgsm_loss"]
            row["fgsm_acc"] = eval_metrics["fgsm_acc"]
            row[f"pgd_{args.eval_pgd_steps}_loss"] = eval_metrics[
                f"pgd_{args.eval_pgd_steps}_loss"
            ]
            row[pgd_key] = eval_metrics[pgd_key]

            row.update(
                gate_to_row(
                    "clean",
                    eval_metrics["clean_gate"],
                )
            )

            row.update(
                gate_to_row(
                    "fgsm",
                    eval_metrics["fgsm_gate"],
                )
            )

            row.update(
                gate_to_row(
                    "pgd",
                    eval_metrics["pgd_gate"],
                )
            )

            print()
            print(
                f"Epoch [{epoch:03d}/{args.epochs}] "
                f"temp={temperature:.3f} "
                f"train_loss={train_loss:.4f} "
                f"train_clean={train_clean_acc * 100:.2f}% "
                f"train_adv="
                f"{'N/A' if train_adv_acc is None else f'{train_adv_acc * 100:.2f}%'} | "
                f"clean={eval_metrics['clean_acc'] * 100:.2f}% "
                f"fgsm={eval_metrics['fgsm_acc'] * 100:.2f}% "
                f"pgd-{args.eval_pgd_steps}={eval_metrics[pgd_key] * 100:.2f}%"
            )

            print(f"train gate: {format_gate(train_gate)}")
            print(f"clean gate: {format_gate(eval_metrics['clean_gate'])}")
            print(f"fgsm gate:  {format_gate(eval_metrics['fgsm_gate'])}")
            print(f"pgd gate:   {format_gate(eval_metrics['pgd_gate'])}")

            if eval_metrics[pgd_key] > best_pgd_acc:
                best_pgd_acc = eval_metrics[pgd_key]

                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "purifier_state_dict": model.purifier.state_dict(),
                        "classifier_state_dict": model.classifier.state_dict(),
                        "clean_acc": eval_metrics["clean_acc"],
                        "fgsm_acc": eval_metrics["fgsm_acc"],
                        pgd_key: eval_metrics[pgd_key],
                        "epsilon": epsilon,
                        "alpha": alpha,
                        "train_pgd_steps": args.train_pgd_steps,
                        "eval_pgd_steps": args.eval_pgd_steps,
                        "temperature": temperature,
                        "args": vars(args),
                    },
                    best_checkpoint_path,
                )

                print(f"Saved new best checkpoint: {best_checkpoint_path}")

        else:
            print(
                f"Epoch [{epoch:03d}/{args.epochs}] "
                f"temp={temperature:.3f} "
                f"train_loss={train_loss:.4f} "
                f"train_clean={train_clean_acc * 100:.2f}% "
                f"train_adv="
                f"{'N/A' if train_adv_acc is None else f'{train_adv_acc * 100:.2f}%'} "
                f"train_gate=[{format_gate(train_gate)}]"
                f"oracle gate target: {format_gate(train_oracle_gate)}"
            )

        history.append(row)

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "purifier_state_dict": model.purifier.state_dict(),
                "classifier_state_dict": model.classifier.state_dict(),
                "epsilon": epsilon,
                "alpha": alpha,
                "train_pgd_steps": args.train_pgd_steps,
                "eval_pgd_steps": args.eval_pgd_steps,
                "temperature": temperature,
                "args": vars(args),
            },
            latest_checkpoint_path,
        )

        history_path = os.path.join(
            args.output_dir,
            args.history_csv,
        )
        write_csv(history_path, history)

    print()
    print("=" * 100)
    print("Training complete")
    print("=" * 100)
    print(f"Best PGD-{args.eval_pgd_steps} accuracy: {best_pgd_acc * 100:.2f}%")
    print(f"Best checkpoint: {best_checkpoint_path}")
    print(f"Latest checkpoint: {latest_checkpoint_path}")
    print(f"History CSV: {os.path.join(args.output_dir, args.history_csv)}")


if __name__ == "__main__":
    main()