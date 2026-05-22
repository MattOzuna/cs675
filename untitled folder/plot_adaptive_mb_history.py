#!/usr/bin/env python3
"""
Create matplotlib figures for adaptive median-bilateral purifier training history.

Outputs:
  - adaptive_mb_metrics_over_epochs.png
  - adaptive_mb_gate_weights.png
  - adaptive_mb_attack_gate_weights.png
  - adaptive_mb_summary_table.png
  - adaptive_mb_clean_vs_pgd.png

Usage:
  python plot_adaptive_mb_history.py --csv adaptive_mb_history.csv --output-dir figures/adaptive_mb
"""

import argparse
import os
import textwrap

import matplotlib.pyplot as plt
import pandas as pd


def percent(series):
    return series.astype(float) * 100.0


def short_label(label: str, max_width: int = 18) -> str:
    return "\n".join(textwrap.wrap(str(label), max_width))


def find_pgd_acc_column(df: pd.DataFrame) -> str:
    candidates = [c for c in df.columns if c.startswith("pgd_") and c.endswith("_acc")]
    if not candidates:
        raise ValueError("Could not find a PGD accuracy column like 'pgd_5_acc' or 'pgd_20_acc'.")

    def steps(col: str) -> int:
        try:
            return int(col.split("_")[1])
        except Exception:
            return -1

    return sorted(candidates, key=steps)[-1]


def save_metrics_plot(df: pd.DataFrame, pgd_col: str, output_path: str) -> None:
    plt.figure(figsize=(10, 6))

    plt.plot(df["epoch"], percent(df["clean_acc"]), marker="o", label="Clean")
    plt.plot(df["epoch"], percent(df["fgsm_acc"]), marker="o", label="FGSM")
    plt.plot(df["epoch"], percent(df[pgd_col]), marker="o", label=pgd_col.replace("_acc", "").upper())

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Adaptive MB Accuracy Over Training")
    plt.ylim(0, 100)
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_train_gate_plot(df: pd.DataFrame, output_path: str) -> None:
    plt.figure(figsize=(10, 6))

    plt.plot(df["epoch"], percent(df["train_gate_median"]), marker="o", label="Median gate")
    plt.plot(df["epoch"], percent(df["train_gate_bilateral"]), marker="o", label="Bilateral gate")

    plt.xlabel("Epoch")
    plt.ylabel("Average Gate Weight (%)")
    plt.title("Adaptive MB Training Gate Weights")
    plt.ylim(0, 100)
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_attack_gate_plot(df: pd.DataFrame, output_path: str) -> None:
    plt.figure(figsize=(10, 6))

    plt.plot(df["epoch"], percent(df["clean_gate_median"]), marker="o", label="Clean median")
    plt.plot(df["epoch"], percent(df["fgsm_gate_median"]), marker="o", label="FGSM median")
    plt.plot(df["epoch"], percent(df["pgd_gate_median"]), marker="o", label="PGD median")

    plt.xlabel("Epoch")
    plt.ylabel("Median Gate Weight (%)")
    plt.title("Median Gate Weight by Evaluation Condition")
    plt.ylim(0, 100)
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_clean_vs_pgd_plot(df: pd.DataFrame, pgd_col: str, output_path: str) -> None:
    plt.figure(figsize=(8, 6))

    plt.scatter(percent(df["clean_acc"]), percent(df[pgd_col]), s=70)

    for _, row in df.iterrows():
        plt.annotate(
            str(int(row["epoch"])),
            (row["clean_acc"] * 100.0, row[pgd_col] * 100.0),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=8,
        )

    plt.xlabel("Clean Accuracy (%)")
    plt.ylabel(f"{pgd_col.replace('_acc', '').upper()} Accuracy (%)")
    plt.title("Adaptive MB Clean Accuracy vs PGD Robust Accuracy")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_summary_table(df: pd.DataFrame, pgd_col: str, output_path: str) -> None:
    best_pgd_idx = df[pgd_col].astype(float).idxmax()
    best_clean_idx = df["clean_acc"].astype(float).idxmax()
    final_idx = df["epoch"].astype(int).idxmax()

    summary_rows = [
        ("Best PGD", df.loc[best_pgd_idx]),
        ("Best Clean", df.loc[best_clean_idx]),
        ("Final Epoch", df.loc[final_idx]),
    ]

    table_data = []
    for label, row in summary_rows:
        train_adv = row.get("train_adv_acc")
        train_adv_text = "N/A" if pd.isna(train_adv) else f"{float(train_adv) * 100:.2f}%"
        table_data.append([
            label,
            int(row["epoch"]),
            f"{float(row['temperature']):.3f}",
            f"{float(row['clean_acc']) * 100:.2f}%",
            f"{float(row['fgsm_acc']) * 100:.2f}%",
            f"{float(row[pgd_col]) * 100:.2f}%",
            f"{float(row['clean_gate_median']) * 100:.1f}%",
            f"{float(row['clean_gate_bilateral']) * 100:.1f}%",
            train_adv_text,
        ])

    columns = [
        "Selection",
        "Epoch",
        "Temp",
        "Clean",
        "FGSM",
        pgd_col.replace("_acc", "").upper(),
        "Clean Median Gate",
        "Clean Bilateral Gate",
        "Train Adv Acc",
    ]

    fig_height = max(2.5, 0.55 * len(table_data) + 1.4)
    fig_width = 13
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis("off")

    table = ax.table(
        cellText=table_data,
        colLabels=columns,
        cellLoc="center",
        loc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.4)

    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight="bold")
        cell.set_linewidth(0.5)

    ax.set_title("Adaptive MB Training Summary", fontsize=14, pad=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="adaptive_mb_history.csv")
    parser.add_argument("--output-dir", type=str, default="adaptive_mb_figures")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    df = pd.read_csv(args.csv)
    df = df.sort_values("epoch").reset_index(drop=True)
    pgd_col = find_pgd_acc_column(df)

    save_metrics_plot(
        df,
        pgd_col,
        os.path.join(args.output_dir, "adaptive_mb_metrics_over_epochs.png"),
    )
    save_train_gate_plot(
        df,
        os.path.join(args.output_dir, "adaptive_mb_train_gate_weights.png"),
    )
    save_attack_gate_plot(
        df,
        os.path.join(args.output_dir, "adaptive_mb_attack_gate_weights.png"),
    )
    save_clean_vs_pgd_plot(
        df,
        pgd_col,
        os.path.join(args.output_dir, "adaptive_mb_clean_vs_pgd.png"),
    )
    save_summary_table(
        df,
        pgd_col,
        os.path.join(args.output_dir, "adaptive_mb_summary_table.png"),
    )

    print(f"Loaded {len(df)} rows from {args.csv}")
    print(f"Using PGD column: {pgd_col}")
    print(f"Saved figures to: {args.output_dir}")


if __name__ == "__main__":
    main()
