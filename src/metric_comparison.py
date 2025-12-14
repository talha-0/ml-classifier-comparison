import json
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split

try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None

FIG_DIR1 = Path("figures1")
FIG_DIR2 = Path("figures2")
RES_DIR1 = Path("results1")
RES_DIR2 = Path("results2")
for d in (FIG_DIR1, FIG_DIR2):
    d.mkdir(parents=True, exist_ok=True)


def safe_read_csv(path):
    """Read CSV if exists, otherwise return None."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        return pd.read_csv(p)
    except Exception:
        return None


def metric_tradeoff_plot():
    """Create Accuracy vs F1 (macro or weighted) scatter using hp_bests CSVs."""
    rows = []

    df1 = safe_read_csv(RES_DIR1 / "hp_bests.csv")
    if df1 is not None:
        for _, r in df1.iterrows():
            model = r.get("model", "model")
            # prefer macro f1 if present, else weighted
            f1 = r.get("test_f1_macro", r.get("test_f1_weighted", np.nan))
            acc = r.get("test_acc", np.nan)
            rows.append({"dataset": "bank", "model": model, "accuracy": float(acc), "f1": float(f1)})

    df2 = safe_read_csv(RES_DIR2 / "hp_bests_drybean.csv")
    if df2 is not None:
        for _, r in df2.iterrows():
            model = r.get("model", "model")
            f1 = r.get("test_f1_macro", np.nan)
            acc = r.get("test_acc", np.nan)
            rows.append({"dataset": "drybean", "model": model, "accuracy": float(acc), "f1": float(f1)})

    if not rows:
        print("No hp_bests CSVs found in results1/results2. Skipping metric tradeoff plot.")
        return

    df = pd.DataFrame(rows)

    for ds, sub in df.groupby("dataset"):
        plt.figure(figsize=(6, 5))
        plt.scatter(sub["accuracy"], sub["f1"])
        for _, r in sub.iterrows():
            plt.annotate(r["model"], (r["accuracy"], r["f1"]), textcoords="offset points", xytext=(5, 3), fontsize=8)
        plt.xlabel("Test Accuracy")
        plt.ylabel("Test F1 (macro or weighted where available)")
        plt.title(f"Accuracy vs F1 — {ds}")
        plt.grid(alpha=0.2)
        out = (FIG_DIR1 / "accuracy_vs_f1_bank.png") if ds == "bank" else (FIG_DIR2 / "accuracy_vs_f1_drybean.png")
        plt.tight_layout()
        plt.savefig(out)
        plt.close()
        print(f"Saved: {out}")

    # combined plot
    plt.figure(figsize=(7, 5))
    markers = {"bank": "o", "drybean": "s"}
    for ds, sub in df.groupby("dataset"):
        plt.scatter(sub["accuracy"], sub["f1"], label=ds, marker=markers.get(ds, "o"))
        for _, r in sub.iterrows():
            plt.annotate(f"{r['model']}", (r["accuracy"], r["f1"]), textcoords="offset points", xytext=(4, 3), fontsize=7)
    plt.xlabel("Test Accuracy")
    plt.ylabel("Test F1")
    plt.title("Accuracy vs F1 — combined")
    plt.legend()
    plt.grid(alpha=0.2)
    out = FIG_DIR1 / "accuracy_vs_f1_combined.png"
    plt.tight_layout()
    plt.savefig(out)
    plt.close()
    print(f"Saved: {out}")

if __name__ == "__main__":
    metric_tradeoff_plot()
