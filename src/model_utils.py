from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


@dataclass
class TrainingResult:
    models: dict[str, Pipeline]
    metrics: pd.DataFrame
    reports: dict[str, dict]
    confusion_matrices: dict[str, pd.DataFrame]
    test_texts: pd.Series
    test_labels: pd.Series


def build_models(max_features: int = 5000) -> dict[str, Pipeline]:
    def tfidf() -> TfidfVectorizer:
        return TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=max_features,
        )

    return {
        "Logistic Regression": Pipeline(
            [
                ("tfidf", tfidf()),
                ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "Multinomial Naive Bayes": Pipeline(
            [
                ("tfidf", tfidf()),
                ("classifier", MultinomialNB()),
            ]
        ),
        "Linear SVM": Pipeline(
            [
                ("tfidf", tfidf()),
                ("classifier", LinearSVC(random_state=42)),
            ]
        ),
        "Voting Classifier": Pipeline(
            [
                ("tfidf", tfidf()),
                (
                    "classifier",
                    VotingClassifier(
                        estimators=[
                            ("lr", LogisticRegression(max_iter=1000, random_state=42)),
                            ("nb", MultinomialNB()),
                            ("svm", LinearSVC(random_state=42)),
                        ],
                        voting="hard",
                    ),
                ),
            ]
        ),
        "Random Forest (Bagging)": Pipeline(
            [
                ("tfidf", tfidf()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=120,
                        max_depth=None,
                        random_state=42,
                        class_weight="balanced",
                    ),
                ),
            ]
        ),
        "AdaBoost (Boosting)": Pipeline(
            [
                ("tfidf", tfidf()),
                (
                    "classifier",
                    AdaBoostClassifier(
                        estimator=DecisionTreeClassifier(max_depth=1, random_state=42),
                        n_estimators=80,
                        learning_rate=0.8,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def train_and_evaluate(
    df: pd.DataFrame,
    test_size: float = 0.25,
    max_features: int = 5000,
) -> TrainingResult:
    labels = sorted(df["label"].unique())
    stratify = df["label"] if df["label"].value_counts().min() >= 2 else None

    x_train, x_test, y_train, y_test = train_test_split(
        df["text"],
        df["label"],
        test_size=test_size,
        random_state=42,
        stratify=stratify,
    )

    trained_models: dict[str, Pipeline] = {}
    metric_rows = []
    reports: dict[str, dict] = {}
    matrices: dict[str, pd.DataFrame] = {}

    for model_name, model in build_models(max_features=max_features).items():
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test,
            predictions,
            average="weighted",
            zero_division=0,
        )

        trained_models[model_name] = model
        reports[model_name] = classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0,
        )
        matrices[model_name] = pd.DataFrame(
            confusion_matrix(y_test, predictions, labels=labels),
            index=labels,
            columns=labels,
        )
        metric_rows.append(
            {
                "Model": model_name,
                "Accuracy": accuracy_score(y_test, predictions),
                "Precision": precision,
                "Recall": recall,
                "F1-score": f1,
            }
        )

    metrics = pd.DataFrame(metric_rows).sort_values("F1-score", ascending=False)
    return TrainingResult(
        models=trained_models,
        metrics=metrics,
        reports=reports,
        confusion_matrices=matrices,
        test_texts=x_test,
        test_labels=y_test,
    )
