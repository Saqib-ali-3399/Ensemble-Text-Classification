import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from src.data_utils import load_default_dataset, validate_dataset
from src.model_utils import train_and_evaluate


st.set_page_config(
    page_title="Ensemble Text Classification",
    layout="wide",
)


CUSTOM_CSS = """
<style>
    .main .block-container {
        padding-top: 1.5rem;
        max-width: 1180px;
    }
    h1, h2, h3 {
        letter-spacing: 0;
    }
    .metric-panel {
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 1rem;
        background: #ffffff;
    }
    .small-muted {
        color: #64748b;
        font-size: 0.92rem;
    }
</style>
"""


@st.cache_data(show_spinner=False)
def cached_training(dataset: pd.DataFrame, test_size: float, max_features: int):
    return train_and_evaluate(dataset, test_size=test_size, max_features=max_features)


def draw_confusion_matrix(matrix: pd.DataFrame, title: str):
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    st.pyplot(fig, clear_figure=True)


def load_dataset_from_ui() -> pd.DataFrame:
    uploaded_file = st.sidebar.file_uploader("Upload CSV dataset", type=["csv"])
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    return load_default_dataset()


st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.title("Ensemble Text Classification")
st.caption("Ensemble methods demo — Voting, Random Forest (Bagging), AdaBoost (Boosting) for text classification")

st.sidebar.header("Experiment Settings")
raw_df = load_dataset_from_ui()

test_size = st.sidebar.slider("Test set size", min_value=0.15, max_value=0.40, value=0.25, step=0.05)
max_features = st.sidebar.slider("TF-IDF max features", min_value=500, max_value=8000, value=3000, step=500)

try:
    df = validate_dataset(raw_df)
except ValueError as error:
    st.error(str(error))
    st.stop()

label_counts = df["label"].value_counts().sort_index()

overview_cols = st.columns(4)
overview_cols[0].metric("Samples", f"{len(df):,}")
overview_cols[1].metric("Classes", label_counts.shape[0])
overview_cols[2].metric("Train Split", f"{int((1 - test_size) * 100)}%")
overview_cols[3].metric("Test Split", f"{int(test_size * 100)}%")

with st.expander("Preview Dataset", expanded=False):
    left, right = st.columns([2, 1])
    with left:
        st.dataframe(df.head(12), use_container_width=True, hide_index=True)
    with right:
        st.subheader("Class Distribution")
        st.bar_chart(label_counts)

with st.spinner("Training individual and ensemble models..."):
    result = cached_training(df, test_size, max_features)

best_model_name = result.metrics.iloc[0]["Model"]
best_f1 = result.metrics.iloc[0]["F1-score"]

st.subheader("Model Comparison")
st.dataframe(
    result.metrics.style.format(
        {
            "Accuracy": "{:.3f}",
            "Precision": "{:.3f}",
            "Recall": "{:.3f}",
            "F1-score": "{:.3f}",
        }
    ),
    use_container_width=True,
    hide_index=True,
)

chart_df = result.metrics.set_index("Model")[["Accuracy", "F1-score"]]
st.bar_chart(chart_df)

tab_summary, tab_matrix, tab_predict, tab_notes = st.tabs(
    ["Detailed Report", "Confusion Matrix", "Try Prediction", "Lab Notes"]
)

with tab_summary:
    selected_report_model = st.selectbox("Select model report", result.metrics["Model"].tolist())
    report_df = pd.DataFrame(result.reports[selected_report_model]).transpose()
    st.dataframe(report_df, use_container_width=True)
    st.info(f"Best model by weighted F1-score: {best_model_name} ({best_f1:.3f})")

with tab_matrix:
    selected_matrix_model = st.selectbox(
        "Select model confusion matrix",
        result.metrics["Model"].tolist(),
        key="matrix_model",
    )
    draw_confusion_matrix(
        result.confusion_matrices[selected_matrix_model],
        f"{selected_matrix_model} Confusion Matrix",
    )

with tab_predict:
    selected_prediction_model = st.selectbox(
        "Prediction model",
        result.metrics["Model"].tolist(),
        key="prediction_model",
    )
    user_text = st.text_area(
        "Enter text for classification",
        value="The new AI processor improves model training speed and battery efficiency.",
        height=130,
    )
    if st.button("Predict Label", type="primary"):
        if user_text.strip():
            prediction = result.models[selected_prediction_model].predict([user_text.strip()])[0]
            st.success(f"Predicted label: {prediction}")
        else:
            st.warning("Please enter text before prediction.")

with tab_notes:
    st.markdown(
        """
        **What this lab demonstrates**

        - TF-IDF converts raw text into numerical features.
        - Individual classifiers are useful baselines.
        - Voting combines Logistic Regression, Naive Bayes, and Linear SVM.
        - Random Forest represents bagging because it trains many trees on random samples.
        - AdaBoost represents boosting because each weak learner focuses on previous mistakes.

        **Important observation**

        Ensemble models do not always beat every individual model in text classification.
        Text data is often high-dimensional, so linear classifiers and Naive Bayes can be very strong.
        The correct conclusion should be based on measured Accuracy, Precision, Recall, and F1-score.
        """
    )
