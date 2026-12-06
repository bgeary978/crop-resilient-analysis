"""
random_forest.py  -  Random Forest (scikit-learn) for Irish crop-yield class prediction.

What it does
  1. Turns the continuous target (yield_dev_pct) into 3 classes and writes dataset_final.csv
        Low    : yield >=5% BELOW that crop's own average
        Normal : within +/-5%
        High   : yield >=5% ABOVE that crop's own average
  2. Splits by YEAR:  train = 2009-2021, test = last 4 years (2022-2025, never touched while tuning).
     (Each crop-year is 12 near-identical rows, so a random row split would leak.)
  3. Tunes max_depth / min_samples_leaf with 10-fold year-grouped CV (on the training years only).
  4. Reports accuracy, precision, recall, F1, AUC, confusion matrix on the test years.
  5. Records every fold of the 10-fold CV and graphs it.
  6. Draws overfitting / underfitting graphs (learning curve, validation curves, train-vs-CV-vs-test).
  7. Draws the main chart: vertical bars of each column's % contribution to the model.

Usage:  python random_forest.py --data dataset.csv --out_dir rf_outputs
Needs:  dataset.csv (+ dataset_groups.csv) from build_dataset.py
"""
import argparse, os
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GroupKFold, GridSearchCV, learning_curve, validation_curve
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.inspection import permutation_importance

CLASSES = ["Low", "Normal", "High"]          # display order
COLORS = {"Low": "#c0392b", "Normal": "#7f8c8d", "High": "#2e7d32"}
SEED, TEST_YEARS, CLASS_PCT = 42, 4, 5.0
plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False})


# ---------------------------------------------------------------- helpers
def make_classes(dev):
    return np.where(dev <= -CLASS_PCT, "Low", np.where(dev >= CLASS_PCT, "High", "Normal"))


def safe_auc(y_true, proba, model_classes):
    """Macro one-vs-rest AUC over the classes actually present (small folds may miss a class)."""
    y_true = np.asarray(y_true)
    aucs = []
    for i, c in enumerate(model_classes):
        pos = y_true == c
        if 0 < pos.sum() < len(pos):
            aucs.append(roc_auc_score(pos, proba[:, i]))
    return float(np.mean(aucs)) if aucs else np.nan


def score_all(y_true, y_pred, proba, model_classes):
    return {"accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
            "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
            "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "auc": safe_auc(y_true, proba, model_classes)}


def md_table(df, floatfmt="{:.3f}"):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
                                     for v in r) + " |")
    return "\n".join(out)


def save(fig, path):
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def cm_figure(y_true, y_pred, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, data, fmt, sub in ((axes[0], cm, "d", "Counts (rows)"),
                               (axes[1], norm, ".0%", "Row-normalised (% of each true class)")):
        ax.imshow(data, cmap="Blues", vmin=0)
        ax.grid(False)
        ax.set_xticks(range(3)); ax.set_xticklabels(CLASSES)
        ax.set_yticks(range(3)); ax.set_yticklabels(CLASSES)
        ax.set_xlabel("Predicted class"); ax.set_ylabel("True class"); ax.set_title(sub)
        for i in range(3):
            for j in range(3):
                v = data[i, j]
                ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=13,
                        color="white" if v > data.max() * 0.55 else "black")
    fig.suptitle(title, fontsize=12)
    save(fig, path)
    return cm


def load_and_prepare_data(data_path):
    """Load the datasets, create yield classes and save prepared files."""
    raw = pd.read_csv(data_path)
    years = pd.read_csv(
        data_path.replace(".csv", "_groups.csv")
    )["year"].values

    df = raw.drop(columns=["yield_dev_pct"]).copy()
    df["yield_class"] = make_classes(raw["yield_dev_pct"].values)

    final_path = data_path.replace(".csv", "_final.csv")
    df.to_csv(final_path, index=False)

    pd.Series(years, name="year").to_csv(
        final_path.replace(".csv", "_groups.csv"),
        index=False
    )

    X = df.drop(columns=["yield_class"])
    y = df["yield_class"].values
    features = list(X.columns)

    return df, years, X, y, features, final_path


def split_by_year(X, y, years):
    """Split data by year, reserving the most recent four years for testing."""
    all_years = sorted(set(years))
    test_years = all_years[-TEST_YEARS:]

    te = np.isin(years, test_years)
    tr = ~te

    Xtr, ytr, gtr = X[tr], y[tr], years[tr]
    Xte, yte = X[te], y[te]

    return Xtr, ytr, gtr, Xte, yte, all_years, test_years

def summarise_cv_results(folds):
    """Create a cross-validation summary containing mean and standard deviation."""
    cv = pd.DataFrame(folds)[[
        "fold", "held_out_years", "n_rows", "train_accuracy", "accuracy",
        "precision", "recall", "f1", "auc"
    ]]

    cv.rename(columns={"accuracy": "val_accuracy"}, inplace=True)

    summary_row = {
        "fold": "mean",
        "held_out_years": "",
        "n_rows": int(cv.n_rows.sum())
    }
    summary_row.update({
        c: cv[c].mean() for c in cv.columns[3:]
    })

    std_row = {
        "fold": "std",
        "held_out_years": "",
        "n_rows": ""
    }
    std_row.update({
        c: cv[c].std() for c in cv.columns[3:]
    })

    cv_results = pd.concat([
        cv,
        pd.DataFrame([summary_row, std_row])
    ])

    cv_mean = {
        k: cv[v].mean()
        for k, v in {
            "accuracy": "val_accuracy",
            "precision": "precision",
            "recall": "recall",
            "f1": "f1",
            "auc": "auc"
        }.items()
    }

    return cv, cv_results, cv_mean


def analyse_model_performance(m_train, cv_mean, m_test, base_acc):
    """Analyse model fit and compare test accuracy against the baseline."""
    gap_te = m_train["accuracy"] - m_test["accuracy"]
    gap_cv = m_train["accuracy"] - cv_mean["accuracy"]

    if gap_te > 0.15 or gap_cv > 0.15:
        fit = (
            f"**Overfitting.** Training accuracy ({m_train['accuracy']:.2f}) "
            f"is far above cross-validation ({cv_mean['accuracy']:.2f}) "
            f"and test ({m_test['accuracy']:.2f}) accuracy."
        )
    elif m_train["accuracy"] < 0.45:
        fit = (
            "**Underfitting.** Even training accuracy is low, "
            "so the model is too simple or the inputs lack signal."
        )
    else:
        fit = "**Reasonably balanced** between training and unseen-year performance."

    beat = m_test["accuracy"] - base_acc

    beat_txt = (
        f"Test accuracy is {m_test['accuracy']:.2f} versus {base_acc:.2f} "
        f"for always guessing the most common class "
        f"({'+' if beat >= 0 else ''}{beat*100:.1f} percentage points)."
    )

    return fit, beat_txt

def build_report_summary(m_train, cv_mean, m_test, base_acc, years,
                         test_years, train_rows, test_rows, best):
    """Build the model performance summary used in the report."""
    fit, beat_txt = analyse_model_performance(
        m_train, cv_mean, m_test, base_acc
    )

    gap_te = m_train["accuracy"] - m_test["accuracy"]
    gap_cv = m_train["accuracy"] - cv_mean["accuracy"]

    summary = pd.DataFrame({
        "train": m_train,
        "cv_10fold_mean": cv_mean,
        "test_2022_2025": m_test
    }).T

    return fit, beat_txt, summary

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset.csv")
    ap.add_argument("--out_dir", default="rf_outputs")
    ap.add_argument("--threshold", type=float, default=1.0, help="minimum %% contribution per column")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    P = lambda f: os.path.join(a.out_dir, f)

    # ---- 1. data + classes -------------------------------------------------
    df, years, X, y, features, final_path = load_and_prepare_data(a.data)

    print(f"Wrote {final_path}: {df.shape[0]} rows x {df.shape[1]} columns")

    # ---- 2. year-based split ----------------------------------------------
    Xtr, ytr, gtr, Xte, yte, all_years, test_years = split_by_year(
        X, y, years
    )

    tr = np.isin(years, all_years[:-TEST_YEARS])
    te = np.isin(years, test_years)

    print(f"Train years {all_years[0]}-{all_years[-TEST_YEARS-1]} ({tr.sum()} rows) | "
          f"Test years {test_years[0]}-{test_years[-1]} ({te.sum()} rows)")

    cv10 = GroupKFold(n_splits=10)

    # ---- 3. tune on training years only (10-fold grouped CV, macro-F1) -----
    grid = GridSearchCV(RandomForestClassifier(n_estimators=150, random_state=SEED),
                        {"max_depth": [3, 5, 8, 12, None], "min_samples_leaf": [1, 12, 48]},
                        cv=cv10, scoring="f1_macro", n_jobs=-1)
    grid.fit(Xtr, ytr, groups=gtr)
    best = grid.best_params_
    print("Best params (chosen by 10-fold CV on training years):", best)
    pd.DataFrame(grid.cv_results_)[["param_max_depth", "param_min_samples_leaf", "mean_test_score",
                                    "std_test_score"]].sort_values("mean_test_score", ascending=False)\
        .to_csv(P("hyperparameter_search.csv"), index=False)

    rf = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1, **best).fit(Xtr, ytr)
    joblib.dump(rf, P("rf_model.joblib"))
    mc = rf.classes_

    # ---- 4. train / test metrics + baseline --------------------------------
    m_train = score_all(ytr, rf.predict(Xtr), rf.predict_proba(Xtr), mc)
    pred_te, proba_te = rf.predict(Xte), rf.predict_proba(Xte)
    m_test = score_all(yte, pred_te, proba_te, mc)
    dummy = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
    base_acc = accuracy_score(yte, dummy.predict(Xte))
    print("TEST:", {k: round(v, 3) for k, v in m_test.items()}, "| majority-class baseline acc:", round(base_acc, 3))

    # ---- 5. 10-fold CV, every fold recorded --------------------------------
    folds, oof_pred = [], np.empty(len(ytr), dtype=object)
    for k, (i_tr, i_va) in enumerate(cv10.split(Xtr, ytr, gtr), start=1):
        m = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1, **best).fit(Xtr.iloc[i_tr], ytr[i_tr])
        p, pp = m.predict(Xtr.iloc[i_va]), m.predict_proba(Xtr.iloc[i_va])
        oof_pred[i_va] = p
        s = score_all(ytr[i_va], p, pp, m.classes_)
        s["train_accuracy"] = accuracy_score(ytr[i_tr], m.predict(Xtr.iloc[i_tr]))
        s.update(fold=k, held_out_years=", ".join(map(str, sorted(set(gtr[i_va])))), n_rows=len(i_va))
        folds.append(s)
    cv, cv_results, cv_mean = summarise_cv_results(folds)
    print("10-fold CV mean:", {k: round(v, 3) for k, v in cv_mean.items()})

    # ---- 6. metrics summary csv -------------------------------------------
    summ = pd.DataFrame({"train": m_train, "cv_10fold_mean": cv_mean, "test_2022_2025": m_test}).T
    summ.to_csv(P("metrics_summary.csv"))

    # =============================== GRAPHS ===============================
    # (A) MAIN: vertical bar chart - % contribution of every column
    imp = pd.Series(rf.feature_importances_ * 100, index=features).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(12.5, 6.5))
    bars = ax.bar(imp.index, imp.values, color=["#2e7d32" if v >= a.threshold else "#c0392b" for v in imp.values])
    for b, v in zip(bars, imp.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}%", ha="center", fontsize=9)
    ax.axhline(a.threshold, ls="--", c="k", lw=1)
    ax.text(len(imp) - 0.5, a.threshold + 0.4, f"{a.threshold:g}% minimum", ha="right", fontsize=9)
    ax.set_ylabel("Contribution to the model (%)"); ax.set_xlabel("Column (model input)")
    ax.set_title("Random Forest - how much each column contributes to the model\n"
                 "(green = at least the minimum, red = below; sums to 100%)")
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    save(fig, P("01_feature_importance_bar.png"))

    # (A2) supplementary: permutation importance on unseen test years
    pi = permutation_importance(rf, Xte, yte, n_repeats=20, random_state=SEED, scoring="accuracy")
    pser = pd.Series(pi.importances_mean * 100, index=features)
    perr = pd.Series(pi.importances_std * 100, index=features)
    order = pser.sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(12.5, 6))
    ax.bar(order, pser[order], yerr=perr[order], capsize=3,
           color=["#1f77b4" if v > 0 else "#9e9e9e" for v in pser[order]])
    ax.axhline(0, c="k", lw=0.8)
    ax.set_ylabel("Drop in test accuracy when column is shuffled (pct-points)")
    ax.set_title("Supplementary - permutation importance on UNSEEN test years (2022-2025)\n"
                 "(bars at or below 0 = column does not help on new years)")
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    save(fig, P("02_permutation_importance_test.png"))
    pd.DataFrame({"column": imp.index, "contribution_pct": imp.values.round(2),
                  "permutation_drop_in_test_accuracy_pts": pser[imp.index].values.round(2)}
                 ).to_csv(P("feature_importance.csv"), index=False)

    # (B) confusion matrices
    cm_te = cm_figure(yte, pred_te, f"Confusion matrix - TEST years {test_years[0]}-{test_years[-1]}",
                      P("03_confusion_matrix_test.png"))
    cm_oof = cm_figure(ytr, oof_pred.astype(str), "Confusion matrix - 10-fold CV (all out-of-fold predictions)",
                       P("04_confusion_matrix_cv.png"))

    # (C) ROC curves (one-vs-rest) on test
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for c in CLASSES:
        i = list(mc).index(c); pos = yte == c
        if 0 < pos.sum() < len(pos):
            fpr, tpr, _ = roc_curve(pos, proba_te[:, i])
            ax.plot(fpr, tpr, color=COLORS[c], lw=2, label=f"{c} (AUC {roc_auc_score(pos, proba_te[:, i]):.2f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random guessing (0.50)")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC curves (one-vs-rest) - test years\nmacro AUC = {m_test['auc']:.3f}")
    ax.legend(loc="lower right")
    save(fig, P("05_roc_curves_test.png"))

    # (D) test metric summary (+ baseline) and per-class metrics
    fig, ax = plt.subplots(figsize=(8, 5))
    names = ["accuracy", "precision", "recall", "f1", "auc"]
    vals = [m_test[n] for n in names]
    bb = ax.bar(["Accuracy", "Precision\n(macro)", "Recall\n(macro)", "F1\n(macro)", "AUC\n(macro)"], vals,
                color=["#1f77b4"] * 4 + ["#8e44ad"])
    for b, v in zip(bb, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center")
    ax.axhline(base_acc, ls="--", c="#c0392b"); ax.text(4.45, base_acc + 0.01, f"majority-class baseline accuracy {base_acc:.2f}",
                                                         ha="right", color="#c0392b", fontsize=9)
    ax.set_ylim(0, 1.05); ax.set_title(f"Test-set results (unseen years {test_years[0]}-{test_years[-1]})")
    save(fig, P("06_test_metrics.png"))

    prf = precision_recall_fscore_support(yte, pred_te, labels=CLASSES, zero_division=0)
    pc = pd.DataFrame({"class": CLASSES, "precision": prf[0], "recall": prf[1], "f1": prf[2], "support": prf[3]})
    pc.to_csv(P("per_class_metrics_test.csv"), index=False)
    fig, ax = plt.subplots(figsize=(8.5, 5)); w = 0.26; x = np.arange(3)
    for j, (k, col) in enumerate((("precision", "#1f77b4"), ("recall", "#ff7f0e"), ("f1", "#2ca02c"))):
        r = ax.bar(x + (j - 1) * w, pc[k], w, label=k.capitalize(), color=col)
        for b, v in zip(r, pc[k]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"{c}\n(n={s})" for c, s in zip(CLASSES, pc["support"])])
    ax.set_ylim(0, 1.05); ax.legend(); ax.set_title("Precision / recall / F1 per yield class - test years")
    save(fig, P("07_per_class_metrics_test.png"))

    # (E) 10-fold CV, each fold recorded + graphed
    fig, ax = plt.subplots(figsize=(12.5, 5.5)); x = np.arange(10); w = 0.38
    ax.bar(x - w / 2, cv["train_accuracy"], w, label="Training accuracy", color="#aec7e8")
    ax.bar(x + w / 2, cv["val_accuracy"], w, label="Validation accuracy (held-out years)", color="#1f77b4")
    for xi, v in zip(x + w / 2, cv["val_accuracy"]):
        ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=8)
    ax.axhline(cv["val_accuracy"].mean(), ls="--", c="#c0392b")
    ax.text(9.6, cv["val_accuracy"].mean() + 0.015, f"CV mean {cv['val_accuracy'].mean():.3f}", color="#c0392b", ha="right")
    ax.set_xticks(x); ax.set_xticklabels([f"Fold {r.fold}\n{r.held_out_years}" for r in cv.itertuples()], fontsize=8)
    ax.set_ylim(0, 1.08); ax.set_ylabel("Accuracy"); ax.legend(loc="upper right", ncol=2)
    ax.set_title("10-fold cross-validation - accuracy per fold (each fold holds out whole years)")
    save(fig, P("08_cv_accuracy_per_fold.png"))

    fig, ax = plt.subplots(figsize=(12.5, 5.5))
    for col, lab, mk in (("val_accuracy", "Accuracy", "o"), ("precision", "Precision (macro)", "s"),
                         ("recall", "Recall (macro)", "^"), ("f1", "F1 (macro)", "D"), ("auc", "AUC (macro)", "v")):
        ax.plot(cv["fold"], cv[col], marker=mk, lw=1.8, label=f"{lab}  mean {cv[col].mean():.2f}")
    ax.set_xticks(cv["fold"]); ax.set_xlabel("Fold"); ax.set_ylabel("Score"); ax.set_ylim(0, 1.05)
    ax.legend(ncol=3, loc="lower center"); ax.set_title("10-fold cross-validation - every metric, every fold")
    save(fig, P("09_cv_all_metrics_per_fold.png"))

    # (F) OVERFITTING / UNDERFITTING
    # F1. train vs 10-fold CV vs test (the headline over/underfitting comparison)
    fig, ax = plt.subplots(figsize=(10, 5.5)); x = np.arange(5); w = 0.26
    for j, (lab, d, col) in enumerate((("Training", m_train, "#aec7e8"), ("10-fold CV (mean)", cv_mean, "#1f77b4"),
                                       ("Test (unseen years)", m_test, "#08306b"))):
        r = ax.bar(x + (j - 1) * w, [d[n] for n in names], w, label=lab, color=col)
        for b, n in zip(r, names):
            v = d[n]; ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1", "AUC"]); ax.set_ylim(0, 1.08)
    ax.legend(); ax.set_title("Overfitting check: training vs cross-validation vs test\n"
                              "(big drop from training to the other two = overfitting)")
    save(fig, P("10_train_vs_cv_vs_test.png"))

    # F2. learning curve (training-set size)
    sizes, ltr, lva = learning_curve(
        RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1, **best), Xtr, ytr, groups=gtr,
        cv=cv10, train_sizes=np.linspace(0.1, 1.0, 8), scoring="accuracy", n_jobs=-1,
        shuffle=True, random_state=SEED)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for arr, lab, col in ((ltr, "Training accuracy", "#c0392b"), (lva, "Cross-validation accuracy", "#1f77b4")):
        ax.plot(sizes, arr.mean(1), "o-", color=col, label=lab)
        ax.fill_between(sizes, arr.mean(1) - arr.std(1), arr.mean(1) + arr.std(1), color=col, alpha=0.15)
    ax.axhline(base_acc, ls=":", c="k"); ax.text(sizes[-1], base_acc + 0.01, "majority-class baseline", ha="right", fontsize=8)
    ax.set_xlabel("Number of training rows"); ax.set_ylabel("Accuracy"); ax.set_ylim(0, 1.05); ax.legend()
    ax.set_title("Learning curve - does more data close the gap?\n"
                 "(large gap = overfitting; both low = underfitting)")
    save(fig, P("11_learning_curve.png"))
    pd.DataFrame({"train_rows": sizes, "train_acc": ltr.mean(1), "cv_acc": lva.mean(1)}).to_csv(P("learning_curve.csv"), index=False)

    # F3. validation curves: model complexity vs train/CV accuracy
    def vcurve(name, rng, xlabel, fname, base_params, left_text, right_text, chosen, logx=False):
        trs, vas = validation_curve(RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1, **base_params),
                                    Xtr, ytr, param_name=name, param_range=rng, groups=gtr, cv=cv10,
                                    scoring="accuracy", n_jobs=-1)
        fig, ax = plt.subplots(figsize=(9.5, 5.5))
        for arr, lab, col in ((trs, "Training accuracy", "#c0392b"), (vas, "Cross-validation accuracy", "#1f77b4")):
            ax.plot(rng, arr.mean(1), "o-", color=col, label=lab)
            ax.fill_between(rng, arr.mean(1) - arr.std(1), arr.mean(1) + arr.std(1), color=col, alpha=0.15)
        if chosen is not None:
            ax.axvline(chosen, ls="--", c="k", lw=1); ax.text(chosen, 0.04, " chosen", fontsize=9)
        if logx: ax.set_xscale("log")
        ax.set_xlabel(xlabel); ax.set_ylabel("Accuracy"); ax.set_ylim(0, 1.05); ax.legend(loc="center right")
        ax.text(0.02, 0.93, left_text, transform=ax.transAxes, fontsize=9, va="top")
        ax.text(0.98, 0.93, right_text, transform=ax.transAxes, fontsize=9, va="top", ha="right")
        ax.set_title(f"Validation curve - {xlabel}")
        save(fig, P(fname))
        return pd.DataFrame({name: rng, "train_acc": trs.mean(1), "cv_acc": vas.mean(1)})

    d_rng = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30]
    v1 = vcurve("max_depth", d_rng, "max_depth (tree depth; other settings at defaults)", "12_validation_curve_max_depth.png",
                {}, "<- UNDERFITTING\n(trees too simple)", "OVERFITTING ->\n(trees memorise training years)",
                best["max_depth"])
    l_rng = [1, 2, 5, 12, 24, 48, 96, 192]
    v2 = vcurve("min_samples_leaf", l_rng, "min_samples_leaf (rows per leaf; log scale)",
                "13_validation_curve_min_samples_leaf.png", {}, "<- OVERFITTING\n(tiny leaves memorise)",
                "UNDERFITTING ->\n(leaves too coarse)", best["min_samples_leaf"], logx=True)
    v1.to_csv(P("validation_curve_max_depth.csv"), index=False); v2.to_csv(P("validation_curve_min_samples_leaf.csv"), index=False)

    # (G) class balance
    fig, ax = plt.subplots(figsize=(7.5, 4.8)); x = np.arange(3)
    ctr = pd.Series(ytr).value_counts().reindex(CLASSES); cte = pd.Series(yte).value_counts().reindex(CLASSES)
    ax.bar(x - 0.2, ctr, 0.4, label="Train (2009-2021)", color="#1f77b4"); ax.bar(x + 0.2, cte, 0.4, label="Test (2022-2025)", color="#08306b")
    for xi, v in zip(x - 0.2, ctr): ax.text(xi, v + 8, int(v), ha="center", fontsize=9)
    for xi, v in zip(x + 0.2, cte): ax.text(xi, v + 8, int(v), ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(CLASSES); ax.legend(); ax.set_ylabel("Rows")
    ax.set_title("Class balance - yield class (Low / Normal / High)")
    save(fig, P("14_class_balance.png"))

    # =============================== REPORT ===============================
    fit, beat_txt = analyse_model_performance(
        m_train, cv_mean, m_test, base_acc
    )

    gap_te = m_train["accuracy"] - m_test["accuracy"]
    gap_cv = m_train["accuracy"] - cv_mean["accuracy"]

    cmdf = pd.DataFrame(cm_te, index=[f"true {c}" for c in CLASSES], columns=[f"pred {c}" for c in CLASSES]).reset_index().rename(columns={"index": ""})
    rep = f"""# Random Forest report - Irish crop yield class prediction

Generated by `random_forest.py`. All numbers below come from the run that produced the graphs in this folder.

## 1. What the model does
A Random Forest (scikit-learn `RandomForestClassifier`) predicts whether a crop's yield in a given year was **Low**, **Normal** or **High**
relative to that crop's own average, using Irish weather features (Met Eireann monthly station data) and crop type
(CSO Area, Yield and Production of Crops, table AQA04).

## 2. Dataset and target
- `dataset_final.csv`: **{df.shape[0]} rows x {df.shape[1]} columns** ({len(features)} input columns + target `yield_class`).
- One row = one crop x one year x one month ({len(set(years))} years, 9 crops). CSO yield is annual, so it repeats across the 12 months of a crop-year.
- Classes: **Low** = yield >= {CLASS_PCT:g}% below the crop's average, **High** = >= {CLASS_PCT:g}% above, **Normal** = in between.
- Training rows by class: {', '.join(f'{c} {int(ctr[c])}' for c in CLASSES)}. Test rows: {', '.join(f'{c} {int(cte[c])}' for c in CLASSES)}.

## 3. How it was tested
- **Train / test split by year:** train = {all_years[0]}-{all_years[-TEST_YEARS-1]} ({tr.sum()} rows), test = {test_years[0]}-{test_years[-1]} ({te.sum()} rows). The test years were not used for tuning.
  A random row split would leak, because the 12 rows of a crop-year are near-identical.
- **10-fold cross-validation** on the training years, using `GroupKFold` so each fold holds out whole years. Every fold is recorded in `cv_fold_results.csv` (section 6).
- **Hyperparameters** (chosen by 10-fold CV on training years, macro-F1): max_depth = {best['max_depth']}, min_samples_leaf = {best['min_samples_leaf']}, 300 trees.
  Because the same folds were used to choose these, the CV scores are slightly optimistic; the test years are the honest estimate.

## 4. Results
{md_table(summ.reset_index().rename(columns={'index': 'set'}))}

{beat_txt}

Per-class results on the test years:

{md_table(pc)}

Confusion matrix (test years; rows = true class, columns = predicted):

{md_table(cmdf, floatfmt='{:.0f}')}

## 5. Overfitting and underfitting
{fit}

- Training minus test accuracy: **{gap_te*100:.1f}** percentage points; training minus CV accuracy: **{gap_cv*100:.1f}** points.
- `10_train_vs_cv_vs_test.png` compares the three directly. `11_learning_curve.png` shows whether more data would help.
- `12_validation_curve_max_depth.png` and `13_validation_curve_min_samples_leaf.png` show both failure modes: simple trees underfit (both curves low),
  very complex trees overfit (training near 1.0 while CV stays lower). The dashed line marks the setting chosen.

## 6. 10-fold cross-validation (each fold)
{md_table(cv_results, floatfmt='{:.3f}')}

Notes: AUC is `nan` when a fold's held-out year contains only one yield class (AUC needs at least two). Single-year folds have very few
independent observations, so individual fold scores swing widely (the std row in `cv_fold_results.csv` shows this); read the mean, not any one fold.
Fold sizes differ because 13 training years cannot be split into 10 equal groups (3 folds hold out 2 years, 7 hold out 1).

## 7. Column contribution (feature importance)
Main chart: `01_feature_importance_bar.png` (share of the model's splits attributable to each column; sums to 100%).
`02_permutation_importance_test.png` is a stricter cross-check: how much test accuracy drops when a column is shuffled on unseen years.

{md_table(pd.read_csv(P('feature_importance.csv')), floatfmt='{:.2f}')}

Columns below the {a.threshold:g}% minimum: {', '.join(imp.index[imp < a.threshold]) or 'none'}.

## 8. Metric glossary
- **Accuracy:** share of rows classified correctly.
- **Precision (per class):** of the rows the model called this class, how many really were. Macro = average over the 3 classes.
- **Recall (per class):** of the rows that really were this class, how many the model found.
- **F1:** harmonic mean of precision and recall (low if either is low). Macro = average over classes.
- **AUC:** how well predicted probabilities rank true class members above non-members (1.0 perfect, 0.5 = random). Macro one-vs-rest.
- **Confusion matrix:** counts of true class vs predicted class; the diagonal is correct predictions.
- **Overfitting:** great on training data, much worse on unseen data. **Underfitting:** poor even on training data.
- **10-fold CV:** train/validate 10 times, each time holding out different years; the spread across folds shows how stable the result is.

## 9. Caveats
- Only {len(set(years))} independent years; test = {TEST_YEARS} years, so test scores are noisy.
- Weather is from Cork and Kerry stations; CSO yield is national (most Irish tillage is in the south-east and east).
- Within a year, many columns repeat across crops and months, so the effective sample is far smaller than {df.shape[0]} rows.
- Oilseed rape is treated as autumn-sown (assumption in `build_dataset.py`).
"""
    open(P("random_forest_report.md"), "w", encoding="utf-8").write(rep)
    print("\nAll outputs written to", a.out_dir)


if __name__ == "__main__":
    main()