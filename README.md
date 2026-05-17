# Lab No. 8: Ensemble Learning for Text Classification

Course: Natural Language Processing Lab  
Batch: AI-23

This project demonstrates ensemble learning for text classification using:

- Individual models: Logistic Regression, Multinomial Naive Bayes, Linear SVM
- Voting Classifier
- Bagging using Random Forest
- Boosting using AdaBoost

The project includes a Streamlit UI where you can train models, compare accuracy/F1-score, inspect confusion matrices, and test predictions on new text.

## Project Structure

```text
Lab 8 Ensemble Text Classification/
├── app.py
├── requirements.txt
├── README.md
├── lab_report.md
├── data/
│   └── sample_text_dataset.csv
├── src/
│   ├── __init__.py
│   ├── data_utils.py
│   └── model_utils.py
└── .vscode/
    └── launch.json
```

## How to Run in VS Code

1. Open this folder in VS Code.
2. Use Python 3.10, 3.11, or 3.12. Python 3.12 is recommended.
3. Open the terminal in VS Code.
4. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

5. Install requirements:

```bash
pip install -r requirements.txt
```

6. Run the UI:

```bash
streamlit run app.py
```

The app will open in your browser, usually at `http://localhost:8501`.

If your system's default `python3` is Python 3.14 and package installation starts compiling pandas or scikit-learn, create the environment with Python 3.12 instead:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset Format

The app accepts CSV files with two columns:

```text
text,label
```

Example:

```text
"The team won the football match",sports
"Doctors recommend daily exercise",health
```

## Lab Tasks Covered

- Text preprocessing with TF-IDF
- Training individual classifiers
- Training ensemble classifiers
- Accuracy, precision, recall, and F1-score comparison
- Confusion matrix visualization
- Prediction on custom text input
