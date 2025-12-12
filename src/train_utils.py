import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
import matplotlib.pyplot as plt

try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None

from train_utils import load_dry_bean_dataframe, get_dry_bean_feature_columns

ROOT = Path("content2")
FIG_DIR = ROOT / "figures2"
RES_DIR = ROOT / "results2"
MODEL_DIR = ROOT / "models2"

for d in (FIG_DIR, RES_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)

def make_preprocessor():
    """
    Return a StandardScaler for numeric features.
    """
    return StandardScaler()

def evaluate_pipeline(pipe, X_train, y_train, X_test, y_test, cv):
    """
    Cross-validate the pipeline (accuracy and macro F1) on training data,
    fit on full training set, and return train/val means plus test metrics and confusion matrix.
    """
    cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=["accuracy", "f1_macro"], return_train_score=True, n_jobs=-1)
    train_acc = float(np.mean(cv_res["train_accuracy"]))
    val_acc = float(np.mean(cv_res["test_accuracy"]))
    train_f1_macro = float(np.mean(cv_res["train_f1_macro"]))
    val_f1_macro = float(np.mean(cv_res["test_f1_macro"]))
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    try:
        y_proba = pipe.predict_proba(X_test)
        if y_proba.ndim == 2 and y_proba.shape[1] > 1:
            test_roc = float(roc_auc_score(y_test, y_proba, multi_class="ovr"))
        else:
            test_roc = float("nan")
    except Exception:
        test_roc = float("nan")
    test_acc = float(accuracy_score(y_test, y_pred))
    test_f1_macro = float(f1_score(y_test, y_pred, average="macro"))
    cm = confusion_matrix(y_test, y_pred)
    return {
        "train_acc": train_acc,
        "val_acc": val_acc,
        "train_f1_macro": train_f1_macro,
        "val_f1_macro": val_f1_macro,
        "test_acc": test_acc,
        "test_f1_macro": test_f1_macro,
        "test_roc_ovr": test_roc,
        "confusion_matrix": cm
    }

def run_hp_loop(name, X_train, y_train, X_test, y_test, cv, scaler, param_name, param_values, estimator_constructor, label_encoder):
    """
    For each hyperparameter value: build estimator, evaluate via cross-validation,
    plot train/val macro-F1 vs hyperparameter, pick best by val macro-F1,
    fit on full training set and return per-value records and best-summary (with confusion matrix decoded).
    """
    records = []
    train_scores = []
    val_scores = []
    for v in param_values:
        est = estimator_constructor(v)
        pipe = Pipeline([("scale", scaler), ("est", est)])
        res = evaluate_pipeline(pipe, X_train, y_train, X_test, y_test, cv)
        records.append({"model": name, "param_name": param_name, "param_value": v, **res})
        train_scores.append(res["train_f1_macro"])
        val_scores.append(res["val_f1_macro"])
    x = list(range(len(param_values)))
    plt.figure(figsize=(6,4))
    plt.plot(x, train_scores, "o-", label="train F1 macro")
    plt.plot(x, val_scores, "o-", label="val F1 macro")
    plt.xticks(x, [str(p) for p in param_values])
    plt.xlabel(param_name)
    plt.ylabel("F1 (macro)")
    plt.title(f"{name}: {param_name} curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}_{param_name}_curve.png")
    plt.close()
    df = pd.DataFrame(records)
    df.to_csv(RES_DIR / f"{name}_{param_name}_records.csv", index=False)
    best_idx = int(df["val_f1_macro"].idxmax())
    best_row = df.loc[best_idx].to_dict()
    cm = best_row["confusion_matrix"]
    if isinstance(cm, np.ndarray):
        cm_display = cm
    else:
        cm_display = np.array(cm)
    best_row["confusion_matrix"] = cm_display
    # decode class indices to original labels for readability in summary (if label_encoder provided)
    if label_encoder is not None:
        try:
            classes = label_encoder.inverse_transform(np.arange(label_encoder.classes_.shape[0]))
            best_row["class_labels"] = classes.tolist()
        except Exception:
            best_row["class_labels"] = None
    return df, best_row

def plot_confusion(cm, title, out_path, class_labels=None):
    """
    Plot and save confusion matrix array cm, optionally label axes with class_labels.
    """
    plt.figure(figsize=(6,5))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8)
    if class_labels is not None:
        plt.xticks(np.arange(len(class_labels)), class_labels, rotation=45, ha="right", fontsize=8)
        plt.yticks(np.arange(len(class_labels)), class_labels, fontsize=8)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def experiments(dataset_path="datasets/dry_bean/Dry_Bean_Dataset.xlsx", test_size=0.2, random_state=42):
    """
    Run compact experiments for Dry Bean multiclass dataset:
    Random Forest, SVM, XGBoost (if available), and k-NN.
    Focus on macro F1 while also reporting accuracy and multiclass ROC-OVR where possible.
    """
    df = load_dry_bean_dataframe(dataset_path)
    X, y = get_dry_bean_feature_columns(df)
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    class_counts = pd.Series(y).value_counts().sort_index()
    plt.figure(figsize=(6,4))
    plt.bar([str(c) for c in class_counts.index], class_counts.values)
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.title("Dry Bean Class distribution")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "class_distribution_drybean.png")
    plt.close()
    X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=test_size, stratify=y_enc, random_state=random_state)
    scaler = make_preprocessor()
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
    all_dfs = []
    bests = []

    rf_values = [2, 4, 8, 12]
    def rf_ctor(v):
        return RandomForestClassifier(n_estimators=50, max_depth=int(v), max_features="sqrt", class_weight="balanced_subsample", n_jobs=-1)
    df_rf, best_rf = run_hp_loop("RandomForest", X_train, y_train, X_test, y_test, cv, scaler, "max_depth", rf_values, rf_ctor, le)
    all_dfs.append(df_rf); bests.append(best_rf)
    plot_confusion(best_rf["confusion_matrix"], "RF Confusion Matrix", FIG_DIR / "RF_confusion_matrix_drybean.png", class_labels=le.inverse_transform(np.arange(len(le.classes_))))

    svm_values = [0.01, 0.1, 1.0, 10.0]
    def svm_ctor(v):
        return SVC(C=float(v), kernel="rbf", probability=True)
    df_svm, best_svm = run_hp_loop("SVM", X_train, y_train, X_test, y_test, cv, scaler, "C", svm_values, svm_ctor, le)
    all_dfs.append(df_svm); bests.append(best_svm)
    plot_confusion(best_svm["confusion_matrix"], "SVM Confusion Matrix", FIG_DIR / "SVM_confusion_matrix_drybean.png", class_labels=le.inverse_transform(np.arange(len(le.classes_))))

    if XGBClassifier is not None:
        xgb_values = [50, 100, 200]
        def xgb_ctor(v):
            return XGBClassifier(n_estimators=int(v), max_depth=3, learning_rate=0.1, use_label_encoder=False, eval_metric="mlogloss", verbosity=0)
        df_xgb, best_xgb = run_hp_loop("XGBoost", X_train, y_train, X_test, y_test, cv, scaler, "n_estimators", xgb_values, xgb_ctor, le)
        all_dfs.append(df_xgb); bests.append(best_xgb)
        plot_confusion(best_xgb["confusion_matrix"], "XGB Confusion Matrix", FIG_DIR / "XGB_confusion_matrix_drybean.png", class_labels=le.inverse_transform(np.arange(len(le.classes_))))

    knn_values = [1, 3, 5, 7]
    def knn_ctor(v):
        return KNeighborsClassifier(n_neighbors=int(v), p=2)
    df_knn, best_knn = run_hp_loop("KNN", X_train, y_train, X_test, y_test, cv, scaler, "n_neighbors", knn_values, knn_ctor, le)
    all_dfs.append(df_knn); bests.append(best_knn)
    plot_confusion(best_knn["confusion_matrix"], "KNN Confusion Matrix", FIG_DIR / "KNN_confusion_matrix_drybean.png", class_labels=le.inverse_transform(np.arange(len(le.classes_))))

    all_records = pd.concat(all_dfs, ignore_index=True)
    all_records.to_csv(RES_DIR / "all_hp_records_drybean.csv", index=False)
    bests_df = pd.DataFrame(bests)
    bests_df.to_csv(RES_DIR / "hp_bests_drybean.csv", index=False)
    print(bests_df.sort_values("test_f1_macro", ascending=False).reset_index(drop=True))
    return all_records, bests_df

if __name__ == "__main__":
    all_records, bests = experiments(dataset_path="datasets/dry_bean/Dry_Bean_Dataset.xlsx")
    print(bests)
