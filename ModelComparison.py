from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).parent
DATA_PATH = HERE / "final_student_dataset.csv"
METRICS_FIGURE_PATH = HERE / "triage_model_comparison_metrics.png"
CONFUSION_FIGURE_PATH = HERE / "triage_model_comparison_confusion_matrices.png"
PER_CLASS_RECALL_FIGURE_PATH = HERE / "triage_per_class_recall_comparison.png"

TARGET_COL = "needs_help_band"
DROP_COLS = [
    "student_id",
    "source_dataset",
    "at_risk",
    "stress_level_3class",
    "final_score_pct",
    "needs_help_score",
    "needs_help_band",
]
SPLIT_RANDOM_STATE = 0
MODEL_RANDOM_STATE = 42


def build_preprocessor(numeric_columns, categorical_columns, scale_numeric):
    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=numeric_steps), numeric_columns),
            ("cat", Pipeline(steps=categorical_steps), categorical_columns),
        ]
    )


def make_models(numeric_columns, categorical_columns):
    return {
        "Logistic Regression": Pipeline(
            steps=[
                (
                    "preprocessor",
                    build_preprocessor(
                        numeric_columns=numeric_columns,
                        categorical_columns=categorical_columns,
                        scale_numeric=True,
                    ),
                ),
                (
                    "classifier",
                    LogisticRegression(max_iter=1000, random_state=MODEL_RANDOM_STATE),
                ),
            ]
        ),
        "Decision Tree": Pipeline(
            steps=[
                (
                    "preprocessor",
                    build_preprocessor(
                        numeric_columns=numeric_columns,
                        categorical_columns=categorical_columns,
                        scale_numeric=False,
                    ),
                ),
                (
                    "classifier",
                    DecisionTreeClassifier(max_depth=12, random_state=MODEL_RANDOM_STATE),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                (
                    "preprocessor",
                    build_preprocessor(
                        numeric_columns=numeric_columns,
                        categorical_columns=categorical_columns,
                        scale_numeric=False,
                    ),
                ),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=100,
                        max_depth=15,
                        random_state=MODEL_RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def plot_metric_comparison(results_df, class_labels):
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    score_columns = ["cv_mean_accuracy", "test_accuracy", "cv_mean_f1_macro"]
    results_df.plot(
        x="model",
        y=score_columns,
        kind="bar",
        ax=axes[0],
        rot=0,
        color=["#4C78A8", "#F58518", "#54A24B"],
    )
    axes[0].set_ylim(0.0, 1.0)
    axes[0].set_title("CV and Test Score Comparison")
    axes[0].set_ylabel("Score")
    axes[0].legend(["5-Fold CV Accuracy", "Test Accuracy", "5-Fold CV Macro F1"])

    class_colors = plt.cm.Set2(np.linspace(0, 1, len(class_labels)))
    f1_data = pd.DataFrame(
        {
            label: [report[label]["f1-score"] for report in results_df["classification_report"]]
            for label in class_labels
        },
        index=results_df["model"],
    )
    f1_data.plot(
        kind="bar",
        ax=axes[1],
        rot=0,
        color=class_colors,
    )
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_title("Per-Class F1 Score Comparison")
    axes[1].set_ylabel("F1 Score")
    axes[1].legend(title="Triage Band")

    fig.tight_layout()
    fig.savefig(METRICS_FIGURE_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(results_df, class_labels):
    plt.style.use("default")
    fig, axes = plt.subplots(1, len(results_df), figsize=(18, 5), constrained_layout=True)

    for axis, (_, row) in zip(axes, results_df.iterrows()):
        matrix = row["confusion_matrix"]
        image = axis.imshow(matrix, cmap="Blues")
        threshold = matrix.max() / 2.0 if matrix.size > 0 else 0

        axis.set_title(f"{row['model']} (Test Acc: {row['test_accuracy']:.3f})")
        axis.set_xticks(np.arange(len(class_labels)))
        axis.set_yticks(np.arange(len(class_labels)))
        axis.set_xticklabels(class_labels, rotation=30, ha="right")
        axis.set_yticklabels(class_labels)
        axis.set_xlabel("Predicted Band")
        axis.set_ylabel("Actual Band")

        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                val = matrix[i, j]
                text_color = "white" if val > threshold else "black"
                axis.text(j, i, f"{val:,}", ha="center", va="center", color=text_color, fontsize=9)

    fig.colorbar(image, ax=axes, fraction=0.03, pad=0.04)
    fig.savefig(CONFUSION_FIGURE_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_recall_comparison(results_df, class_labels):
    plt.style.use("seaborn-v0_8-whitegrid")

    recall_by_model = {}
    for _, row in results_df.iterrows():
        matrix = row["confusion_matrix"]
        row_totals = matrix.sum(axis=1)
        per_class_recall = np.divide(
            matrix.diagonal(),
            row_totals,
            out=np.zeros_like(matrix.diagonal(), dtype=float),
            where=row_totals > 0,
        )
        recall_by_model[row["model"]] = per_class_recall

    recall_df = pd.DataFrame(recall_by_model, index=class_labels)

    fig, ax = plt.subplots(figsize=(10, 6))
    recall_df.plot(kind="bar", ax=ax, rot=0, color=["#4C78A8", "#F58518", "#54A24B"])
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Recall (True Positive Rate)")
    ax.set_title("Per-Class Recall Across Models")
    ax.legend(title="Model")

    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=8)

    fig.tight_layout()
    fig.savefig(PER_CLASS_RECALL_FIGURE_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=DROP_COLS, errors="ignore")
    y = df[TARGET_COL]

    numeric_columns = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_columns = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=SPLIT_RANDOM_STATE,
        stratify=y,
    )

    # Preserve canonical triage order if present, otherwise use sorted unique labels
    preferred_order = ["Green", "Amber", "Red"]
    unique_labels = list(pd.unique(y))
    if set(preferred_order).issubset(set(unique_labels)):
        class_labels = preferred_order + [lbl for lbl in unique_labels if lbl not in preferred_order]
    else:
        class_labels = sorted(unique_labels)

    models = make_models(numeric_columns, categorical_columns)
    results = []

    scoring = {
        "accuracy": "accuracy",
        "f1_macro": "f1_macro",
    }

    for model_name, pipeline in models.items():
        cv_results = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=5,
            scoring=scoring,
            return_train_score=True,
            n_jobs=-1,
        )

        pipeline.fit(X_train, y_train)
        y_test_pred = pipeline.predict(X_test)

        results.append(
            {
                "model": model_name,
                "cv_mean_train_acc": cv_results["train_accuracy"].mean(),
                "cv_mean_accuracy": cv_results["test_accuracy"].mean(),
                "cv_std_accuracy": cv_results["test_accuracy"].std(),
                "cv_mean_f1_macro": cv_results["test_f1_macro"].mean(),
                "cv_mean_fit_time_s": cv_results["fit_time"].mean(),
                "test_accuracy": accuracy_score(y_test, y_test_pred),
                "classification_report": classification_report(
                    y_test,
                    y_test_pred,
                    labels=class_labels,
                    target_names=class_labels,
                    output_dict=True,
                    zero_division=0,
                ),
                "confusion_matrix": confusion_matrix(
                    y_test,
                    y_test_pred,
                    labels=class_labels,
                ),
            }
        )

    results_df = (
        pd.DataFrame(results)
        .sort_values(by="cv_mean_f1_macro", ascending=False)
        .reset_index(drop=True)
    )

    summary_cols = [
        "model",
        "cv_mean_train_acc",
        "cv_mean_accuracy",
        "cv_std_accuracy",
        "cv_mean_f1_macro",
        "test_accuracy",
        "cv_mean_fit_time_s",
    ]
    print("\nModel Comparison Summary\n")
    print(results_df[summary_cols].to_string(index=False))

    print("\nPer-Class F1 Scores\n")
    f1_summary = pd.DataFrame(
        {
            "model": results_df["model"],
            **{
                label: results_df["classification_report"].apply(lambda report: report[label]["f1-score"])
                for label in class_labels
            },
        }
    )
    print(f1_summary.to_string(index=False))

    plot_metric_comparison(results_df, class_labels)
    plot_confusion_matrices(results_df, class_labels)
    plot_per_class_recall_comparison(results_df, class_labels)

    print(f"\nSaved figure: {METRICS_FIGURE_PATH}")
    print(f"Saved figure: {CONFUSION_FIGURE_PATH}")
    print(f"Saved figure: {PER_CLASS_RECALL_FIGURE_PATH}")


if __name__ == "__main__":
    main()