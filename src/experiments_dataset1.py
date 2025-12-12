import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt
from train_utils import load_bank_marketing_dataframe, get_feature_column_lists

FIG_DIR = Path("figures1")
RES_DIR = Path("results1")

for d in (FIG_DIR, RES_DIR):
    d.mkdir(parents=True, exist_ok=True)

def make_preprocessor(num_cols, cat_cols):
    """
    Build a ColumnTransformer: scale numeric features and one-hot encode categorical features.
    """
    transformers = []
    if num_cols:
        transformers.append(("num", StandardScaler(), num_cols))
    if cat_cols:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0)

def evaluate_pipeline(pipe, X_train, y_train, X_test, y_test, cv):
    """
    Cross-validate the pipeline on training data,
    fit on full training set, and return train/val means plus test metrics and confusion matrix.
    """
    cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=["accuracy", "f1_weighted", "f1_macro", "roc_auc"], return_train_score=True, n_jobs=-1)
    train_acc = float(np.mean(cv_res["train_accuracy"]))
    val_acc = float(np.mean(cv_res["test_accuracy"]))
    train_f1_weighted = float(np.mean(cv_res["train_f1_weighted"]))
    val_f1_weighted = float(np.mean(cv_res["test_f1_weighted"]))
    train_f1_macro = float(np.mean(cv_res["train_f1_macro"]))
    val_f1_macro = float(np.mean(cv_res["test_f1_macro"]))
    train_roc = float(np.mean(cv_res["train_roc_auc"]))
    val_roc = float(np.mean(cv_res["test_roc_auc"]))
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    try:
        y_proba = pipe.predict_proba(X_test)[:, 1]
        test_roc = float(roc_auc_score(y_test, y_proba))
    except Exception:
        test_roc = float("nan")
    test_acc = float(accuracy_score(y_test, y_pred))
    test_f1_weighted = float(f1_score(y_test, y_pred, average="weighted"))
    test_f1_macro = float(f1_score(y_test, y_pred, average="macro"))
    cm = confusion_matrix(y_test, y_pred)
    return {
        "train_acc": train_acc,
        "val_acc": val_acc,
        "train_f1_weighted": train_f1_weighted,
        "val_f1_weighted": val_f1_weighted,
        "train_f1_macro": train_f1_macro,
        "val_f1_macro": val_f1_macro,
        "train_roc": train_roc,
        "val_roc": val_roc,
        "test_acc": test_acc,
        "test_f1_weighted": test_f1_weighted,
        "test_f1_macro": test_f1_macro,
        "test_roc": test_roc,
        "confusion_matrix": cm
    }

def run_hp_loop(name, X_train, y_train, X_test, y_test, cv, preproc, param_name, param_values, estimator_constructor):
    """
    For each value in param_values build an estimator with estimator_constructor(value),
    evaluate via cross-validation, create a hyperparameter curve plot for train/val F1,
    pick best value by validation F1, fit on full train and return per-value records and best-summary.
    """
    records = []
    train_scores = []
    val_scores = []
    for v in param_values:
        est = estimator_constructor(v)
        pipe = Pipeline([("pre", preproc), ("est", est)])
        res = evaluate_pipeline(pipe, X_train, y_train, X_test, y_test, cv)
        records.append({"model": name, "param_name": param_name, "param_value": v, **res})
        train_scores.append(res["train_f1_weighted"])
        val_scores.append(res["val_f1_weighted"])
    x = list(range(len(param_values)))
    plt.figure(figsize=(6,4))
    plt.plot(x, train_scores, "o-", label="train F1 weighted")
    plt.plot(x, val_scores, "o-", label="val F1 weighted")
    plt.xticks(x, [str(p) for p in param_values])
    plt.xlabel(param_name)
    plt.ylabel("F1 (weighted)")
    plt.title(f"{name}: {param_name} curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}_{param_name}_curve.png")
    plt.close()
    df = pd.DataFrame(records)
    df.to_csv(RES_DIR / f"{name}_{param_name}_records.csv", index=False)
    best_idx = int(df["val_f1_weighted"].idxmax())
    best_row = df.loc[best_idx].to_dict()
    return df, best_row

def plot_confusion(cm, title, out_path):
    """
    Plot and save confusion matrix array cm.
    """
    plt.figure(figsize=(4,3))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, int(cm[i, j]), ha="center", va="center")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def experiments(dataset_path="datasets/bank+marketing/bank/bank-full.csv", test_size=0.2, random_state=42):
    """
    Run experiments for Logistic Regression, Random Forest, MLP, and Decision Tree.
    Focus on F1, accuracy and ROC-AUC.
    Save hyperparameter curves, class distribution, and confusion matrices for best models.
    """
    df = load_bank_marketing_dataframe(dataset_path)
    num_cols, cat_cols = get_feature_column_lists(df, target_col="y")
    X = df.drop(columns=["y"])
    y = df["y"].astype(int).values
    class_counts = pd.Series(y).value_counts().sort_index()
    plt.figure(figsize=(4,3))
    plt.bar([str(c) for c in class_counts.index], class_counts.values)
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.title("Class distribution")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "class_distribution.png")
    plt.close()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)
    preproc = make_preprocessor(num_cols, cat_cols)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
    all_dfs = []
    bests = []

    lr_values = [0.001, 0.01, 0.1, 1.0, 10.0, 100, 1000]
    def lr_ctor(v):
        return LogisticRegression(solver="liblinear", l1_ratio=0, C=float(v), max_iter=100)
    df_lr, best_lr = run_hp_loop("LogisticRegression", X_train, y_train, X_test, y_test, cv, preproc, "C", lr_values, lr_ctor)
    all_dfs.append(df_lr); bests.append(best_lr)
    plot_confusion(best_lr["confusion_matrix"], "LogReg Confusion Matrix", FIG_DIR / "LogReg_confusion_matrix.png")

    rf_values = [1, 2, 4, 6, 10, 20, 40, 60, 80, 100]
    def rf_ctor(v):
        return RandomForestClassifier(n_estimators=30, max_depth=int(v), min_samples_leaf=2)
    df_rf, best_rf = run_hp_loop("RandomForest", X_train, y_train, X_test, y_test, cv, preproc, "max_depth", rf_values, rf_ctor)
    all_dfs.append(df_rf); bests.append(best_rf)
    plot_confusion(best_rf["confusion_matrix"], "RF Confusion Matrix", FIG_DIR / "RF_confusion_matrix.png")

    mlp_values = [(1,), (5,), (10,), (20,), (30,)]
    def mlp_ctor(v):
        return MLPClassifier(hidden_layer_sizes=v, max_iter=200, learning_rate_init=0.01, alpha=1e-4)
    df_mlp, best_mlp = run_hp_loop("MLP", X_train, y_train, X_test, y_test, cv, preproc, "hidden_layer_sizes", mlp_values, mlp_ctor)
    all_dfs.append(df_mlp); bests.append(best_mlp)
    plot_confusion(best_mlp["confusion_matrix"], "MLP Confusion Matrix", FIG_DIR / "MLP_confusion_matrix.png")

    dt_values = [1, 3, 5, 7, 10, 15, 20, None]
    def dt_ctor(v):
        return DecisionTreeClassifier(max_depth=v, criterion="entropy", random_state=random_state)
    df_dt, best_dt = run_hp_loop("DecisionTree", X_train, y_train, X_test, y_test, cv, preproc, "max_depth", dt_values, dt_ctor)
    all_dfs.append(df_dt); bests.append(best_dt)
    plot_confusion(best_dt["confusion_matrix"], "DT Confusion Matrix", FIG_DIR / "DT_confusion_matrix.png")

    all_records = pd.concat(all_dfs, ignore_index=True)
    all_records.to_csv(RES_DIR / "all_hp_records.csv", index=False)
    bests_df = pd.DataFrame(bests)
    bests_df.to_csv(RES_DIR / "hp_bests.csv", index=False)
    print(bests_df.sort_values("test_f1_weighted", ascending=False).reset_index(drop=True))
    return all_records, bests_df

if __name__ == "__main__":
    all_records, bests = experiments(dataset_path="datasets/bank+marketing/bank/bank-full.csv")
    print(bests)