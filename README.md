# Spam Mail Classification — NLP & Machine Learning

A machine learning project that classifies text messages as **Spam** or **Ham (legitimate)** using Natural Language Processing and classical classification models. The repository combines model experimentation, serialized artifacts and an interactive PyQt desktop application for local inference.

## Project highlights

- Text normalization, English-language tokenization, stop-word removal and Porter stemming with NLTK.
- TF-IDF vectorization for transforming processed text into numerical features.
- Model comparison across classical classification approaches in the training experiments.
- A desktop interface that lets users enter sample text, choose between SVC and Naive Bayes, and view a predicted class and confidence display.
- Saved model artifacts for repeatable local inference without retraining on each launch.

## ML workflow

```mermaid
flowchart TD
    D[Labeled messages] --> P[Text preprocessing]
    P --> F[TF-IDF features]
    F --> T[Model training and evaluation]
    T --> A[Saved model artifacts]
    U[User text] --> R[Same preprocessing]
    R --> I[Vectorizer and selected classifier]
    A --> I
    I --> O[Spam or Ham prediction]
```

The desktop application loads the fitted TF-IDF vectorizer and trained Support Vector Classifier and Naive Bayes artifacts. It applies the same style of text normalization before classification.

## Models and evaluation

The original project experiments include Naive Bayes, Logistic Regression, SVM, KNN, Decision Tree, Bagging and AdaBoost. The runtime UI exposes two classifiers: SVC and Naive Bayes.

Evaluation considers accuracy, precision, recall, F1-score and confusion matrices. Inspect the [project report](Report/) and [training materials](train/) for the original experiments. No unverified numerical performance claims are included here: spam filtering should be tested on representative held-out messages, including false positives and false negatives.

## Technology stack

| Area | Tools |
| --- | --- |
| Language | Python |
| NLP | NLTK, Porter stemmer, TF-IDF |
| Machine learning | Scikit-learn |
| Data analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, WordCloud |
| Desktop application | PyQt5 |

## Repository structure

```text
Data/                Dataset materials
train/               Training and evaluation experiments
best_models/         Serialized TF-IDF and classifier artifacts
Report/              Project report
Front_end.py         PyQt desktop classification application
requirements.txt     Python dependencies
```

## Getting started

From the repository root, use an isolated Python environment compatible with the listed dependencies:

```bash
python -m venv .venv
# Activate the virtual environment for your operating system
python -m pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')"
python Front_end.py
```

The desktop app loads best_models/tfidf.pkl, best_models/svc_best.pkl and best_models/nb_model.pkl. Only load trusted serialized model files: Python pickle can execute code when deserialized. If dependency versions do not match the saved artifacts, recreate the models in a compatible environment.

## Project scope

This is an offline classification demonstration, not a production email gateway or a security guarantee. Model confidence is not a substitute for independent calibration, and predictions may be unreliable on unseen languages, phishing styles or new campaigns. Further development could include versioned training pipelines, model calibration, automated evaluation and an inference API.

**Author:** Bashar Alkhawlani — Machine Learning & NLP.
