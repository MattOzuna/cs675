#!/usr/bin/env python3
"""
Create presentation-ready matplotlib figures for fixed-filter fine-tuning results.

Input CSV expected columns include:
    filter, epoch, train_loss, train_clean_acc, train_adv_acc,
    clean_acc, fgsm_acc, pgd_*_acc

Example:
    python plot_fixed_filter_finetune_summary.py \
        --csv fixed_filter_finetune_summary.csv \
        --output-dir figures/finetune
"""

import argparse
import os
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def find_pgd_column(df: pd.DataFrame) -> str:
    pgd_cols = [c for c in df.columns if c.startswith("pgd_") and c.endswith("_acc")]
    if not pgd_cols:
        raise ValueError("Could not find a PGD accuracy column like 'pgd_5_acc' or 'pgd_20_acc'.")
    return pgd_cols[0]


def prettify_filter_name(name: str) -> str:
    replacements = {
        "median_k3_bpda": "Median k=3",
        "median_k5_bpda": "Median k=5",
        "bilateral_k5_ss1.5_sc0.10": "Bilateral k=5\nss=1.5, sc=0.10",
        "bilateral_k3_ss1.0_sc0.10": "Bilateral k=3\nss=1.0, sc=0.10",
        "bitdepth_5_bpda": "Bit-depth 5-bit",
        "bitdepth_4_bpda": "Bit-depth 4-bit",
    }
    return replacements.get(name, name.replace("_", " "))


def percent(series: pd.Series) -> pd.Series:
    return series.astype(float) * 100.0


def save_table(df: pd.DataFrame, pgd_col: str, output_path: str) -> None:
    table_df = pd.DataFrame(
        {
            "Filter": df["filter"].map(lambda x: textwrap.fill(str(x), width=24)),
            "Best\nEpoch": df["epoch"].astype(int),
            "Train Clean\nAcc": percent(df["train_clean_acc"]).map(lambda x: f"{x:.2f}%"),
            "Train Adv\nAcc": percent(df["train_adv_acc"]).map(lambda x: f"{x:.2f}%"),
            "Clean\nAcc": percent(df["clean_acc"]).map(lambda x: f"{x:.2f}%"),
            "FGSM\nAcc": percent(df["fgsm_acc"]).map(lambda x: f"{x:.2f}%"),
            f"PGD-{pgd_col.split('_')[1]}\nAcc": percent(df[pgd_col]).map(lambda x: f"{x:.2f}%"),
        }
    )

    n_rows = len(table_df)
    fig_height = max(3.0, 0.55 * n_rows + 1.4)
    fig, ax = plt.subplots(figsize=(13, fig_height))
    ax.axis("off")

    table = ax.table(
        cellText=table_df.values,
        colLabels=table_df.columns,
        loc="center",
        cellLoc="center",
        colLoc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.55)

    for (row, col), cell in table.get_celld().items():
        cell.set_linewidth(0.6)
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#EAEAEA")
        elif row % 2 == 0:
            cell.set_facecolor("#F7F7F7")

    ax.set_title(
        "Fixed-Filter Fine-Tuning Summary",
        fontsize=15,
        fontweight="bold",
        pad=18,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def save_grouped_bar_chart(df: pd.DataFrame, pgd_col: str, output_path: str) -> None:
    labels = [prettify_filter_name(x) for x in df["filter"]]
    x = np.arange(len(labels))
    width = 0.24

    clean = percent(df["clean_acc"]).to_numpy()
    fgsm = percent(df["fgsm_acc"]).to_numpy()
    pgd = percent(df[pgd_col]).to_numpy()

    fig, ax = plt.subplots(figsize=(13, 6.5))

    bars1 = ax.bar(x - width, clean, width, label="Clean")
    bars2 = ax.bar(x, fgsm, width, label="FGSM")
    bars3 = ax.bar(x + width, pgd, width, label=f"PGD-{pgd_col.split('_')[1]}")

    ax.set_title("Fine-Tuned Fixed Filters: Clean vs Adversarial Accuracy", fontsize=15, fontweight="bold")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for bars in (bars1, bars2, bars3):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def save_pgd_chart(df: pd.DataFrame, pgd_col: str, output_path: str) -> None:
    sorted_df = df.sort_values(pgd_col, ascending=True)
    labels = [prettify_filter_name(x) for x in sorted_df["filter"]]
    pgd = percent(sorted_df[pgd_col]).to_numpy()

    fig_height = max(4.0, 0.65 * len(labels) + 1.4)
    fig, ax = plt.subplots(figsize=(10, fig_height))

    bars = ax.barh(labels, pgd)
    ax.set_title(f"Fine-Tuned Fixed Filters: PGD-{pgd_col.split('_')[1]} Accuracy", fontsize=15, fontweight="bold")
    ax.set_xlabel("Accuracy (%)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    max_x = max(5.0, float(pgd.max()) * 1.20)
    ax.set_xlim(0, max_x)

    for bar in bars:
        width = bar.get_width()
        ax.annotate(
            f"{width:.2f}%",
            xy=(width, bar.get_y() + bar.get_height() / 2),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def save_clean_vs_pgd_scatter(df: pd.DataFrame, pgd_col: str, output_path: str) -> None:
    clean = percent(df["clean_acc"]).to_numpy()
    pgd = percent(df[pgd_col]).to_numpy()
    labels = [prettify_filter_name(x).replace("\n", " ") for x in df["filter"]]

    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.scatter(clean, pgd, s=90)

    for x, y, label in zip(clean, pgd, labels):
        ax.annotate(
            label,
            xy=(x, y),
            xytext=(6, 5),
            textcoords="offset points",
            fontsize=8,
        )

    ax.set_title("Clean Accuracy vs PGD Robustness After Fine-Tuning", fontsize=15, fontweight="bold")
    ax.set_xlabel("Clean Accuracy (%)")
    ax.set_ylabel(f"PGD-{pgd_col.split('_')[1]} Accuracy (%)")
    ax.grid(True, linestyle="--", alpha=0.35)

    x_pad = 2
    y_pad = 3
    ax.set_xlim(max(0, clean.min() - x_pad), min(100, clean.max() + x_pad))
    ax.set_ylim(0, pgd.max() + y_pad)

    fig.tight_layout()
    fig.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="fixed_filter_finetune_summary.csv")
    parser.add_argument("--output-dir", type=str, default="fixed_filter_finetune_figures")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    df = pd.read_csv(args.csv)
    pgd_col = find_pgd_column(df)

    # Preserve CSV order, but ensure numeric columns are floats.
    numeric_cols = [
        "epoch",
        "train_loss",
        "train_clean_acc",
        "train_adv_acc",
        "clean_acc",
        "fgsm_acc",
        pgd_col,
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col])

    table_path = os.path.join(args.output_dir, "fixed_filter_finetune_table.png")
    bar_path = os.path.join(args.output_dir, "fixed_filter_finetune_bar_chart.png")
    pgd_path = os.path.join(args.output_dir, "fixed_filter_finetune_pgd_chart.png")
    scatter_path = os.path.join(args.output_dir, "fixed_filter_finetune_clean_vs_pgd.png")

    save_table(df, pgd_col, table_path)
    save_grouped_bar_chart(df, pgd_col, bar_path)
    save_pgd_chart(df, pgd_col, pgd_path)
    save_clean_vs_pgd_scatter(df, pgd_col, scatter_path)

    print("Saved figures:")
    print(f"  {table_path}")
    print(f"  {bar_path}")
    print(f"  {pgd_path}")
    print(f"  {scatter_path}")


if __name__ == "__main__":
    main()
