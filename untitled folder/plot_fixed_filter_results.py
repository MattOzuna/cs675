"""
Create a table figure and bar chart for fixed-filter adversarial defense results.

Expected CSV columns:
    filter, clean_acc, fgsm_acc, pgd_20_acc, epsilon, alpha, pgd_steps

Usage:
    python plot_fixed_filter_results.py --csv fixed_filter_results.csv

Outputs:
    fixed_filter_table.png
    fixed_filter_bar_chart.png
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def format_filter_name(name: str) -> str:
    """Make long filter names easier to read in figures."""
    replacements = {
        "identity": "Identity",
        "gaussian": "Gaussian",
        "bilateral": "Bilateral",
        "median": "Median",
        "bitdepth": "Bit-depth",
        "bpda": "BPDA",
        "_": " ",
    }

    formatted = name
    for old, new in replacements.items():
        formatted = formatted.replace(old, new)

    return formatted


def load_results(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    required_columns = {"filter", "clean_acc", "fgsm_acc"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    # Find the PGD accuracy column dynamically, e.g. pgd_20_acc.
    pgd_columns = [col for col in df.columns if col.startswith("pgd_") and col.endswith("_acc")]
    if not pgd_columns:
        raise ValueError("CSV must include a PGD accuracy column such as 'pgd_20_acc'.")

    pgd_col = pgd_columns[0]

    df = df.copy()
    df["filter_display"] = df["filter"].apply(format_filter_name)

    # Convert accuracies from decimal to percent.
    df["Clean (%)"] = df["clean_acc"] * 100
    df["FGSM (%)"] = df["fgsm_acc"] * 100
    df["PGD (%)"] = df[pgd_col] * 100

    return df


def save_table(df: pd.DataFrame, output_path: Path) -> None:
    table_df = df[["filter_display", "Clean (%)", "FGSM (%)", "PGD (%)"]].copy()
    table_df.columns = ["Filter", "Clean", "FGSM", "PGD"]

    for col in ["Clean", "FGSM", "PGD"]:
        table_df[col] = table_df[col].map(lambda x: f"{x:.2f}%")

    fig_height = max(4, 0.45 * len(table_df) + 1.5)
    fig, ax = plt.subplots(figsize=(12, fig_height))
    ax.axis("off")

    table = ax.table(
        cellText=table_df.values,
        colLabels=table_df.columns,
        loc="center",
        cellLoc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.4)

    # Make header bold.
    for col_idx in range(len(table_df.columns)):
        table[(0, col_idx)].set_text_props(weight="bold")

    # Left-align filter names.
    for row_idx in range(1, len(table_df) + 1):
        table[(row_idx, 0)].set_text_props(ha="left")

    ax.set_title(
        "Fixed Filter Defense Results",
        fontsize=14,
        fontweight="bold",
        pad=16,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_bar_chart(df: pd.DataFrame, output_path: Path) -> None:
    labels = df["filter_display"].tolist()
    clean = df["Clean (%)"].to_numpy()
    fgsm = df["FGSM (%)"].to_numpy()
    pgd = df["PGD (%)"].to_numpy()

    x = np.arange(len(labels))
    width = 0.25

    fig_width = max(12, 0.75 * len(labels))
    fig, ax = plt.subplots(figsize=(fig_width, 6))

    ax.bar(x - width, clean, width, label="Clean")
    ax.bar(x, fgsm, width, label="FGSM")
    ax.bar(x + width, pgd, width, label="PGD")

    ax.set_title("Fixed Filter Accuracy Under Clean, FGSM, and PGD Evaluation")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Filter")
    ax.set_ylim(0, 100)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_pgd_focused_chart(df: pd.DataFrame, output_path: Path) -> None:
    """Optional chart focused on PGD because values are much smaller than clean accuracy."""
    labels = df["filter_display"].tolist()
    pgd = df["PGD (%)"].to_numpy()

    x = np.arange(len(labels))

    fig_width = max(12, 0.75 * len(labels))
    fig, ax = plt.subplots(figsize=(fig_width, 5))

    ax.bar(x, pgd)
    ax.set_title("Fixed Filter PGD Accuracy")
    ax.set_ylabel("PGD Accuracy (%)")
    ax.set_xlabel("Filter")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for idx, value in enumerate(pgd):
        ax.text(idx, value, f"{value:.2f}%", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        type=str,
        default="fixed_filter_results.csv",
        help="Path to fixed_filter_results.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="figures",
        help="Directory where output figures will be saved.",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_results(csv_path)

    table_path = output_dir / "fixed_filter_table.png"
    bar_chart_path = output_dir / "fixed_filter_bar_chart.png"
    pgd_chart_path = output_dir / "fixed_filter_pgd_chart.png"

    save_table(df, table_path)
    save_bar_chart(df, bar_chart_path)
    save_pgd_focused_chart(df, pgd_chart_path)

    print(f"Saved table to: {table_path}")
    print(f"Saved bar chart to: {bar_chart_path}")
    print(f"Saved PGD-focused chart to: {pgd_chart_path}")


if __name__ == "__main__":
    main()
