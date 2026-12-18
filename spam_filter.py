"""SMS spam filter: trains a supervised classifier and reports how well it works.

Usage:
    python spam_filter.py train                 # train, evaluate, save model
    python spam_filter.py predict "some text"   # classify a message
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

DATA = Path(__file__).parent / "data" / "sms.tsv"
MODEL = Path(__file__).parent / "spam_model.joblib"
SEED = 42


def load_data():
    df = pd.read_csv(DATA, sep="\t", header=None, names=["label", "text"])
    df = df.drop_duplicates()  # duplicates across train/test would inflate accuracy
    df["is_spam"] = (df["label"] == "spam").astype(int)
    return df


def make_pipeline(classifier):
    # Turn text into TF-IDF features (words and word pairs), then classify.
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), min_df=2)),
        ("clf", classifier),
    ])


def train():
    df = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["is_spam"], test_size=0.2, random_state=SEED, stratify=df["is_spam"]
    )
    print(f"Messages: {len(df)} ({df['is_spam'].sum()} spam). Train: {len(X_train)}, test: {len(X_test)}\n")

    candidates = {
        "Naive Bayes": MultinomialNB(alpha=0.1),
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    }
    best_name, best_model, best_acc = None, None, -1
    for name, clf in candidates.items():
        model = make_pipeline(clf).fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        print(f"=== {name} ===")
        print(f"Accuracy: {acc:.4f}")
        print(classification_report(y_test, preds, target_names=["ham", "spam"], digits=4))
        print("Confusion matrix [rows=true ham/spam, cols=predicted ham/spam]:")
        print(confusion_matrix(y_test, preds), "\n")
        if acc > best_acc:
            best_name, best_model, best_acc = name, model, acc

    joblib.dump(best_model, MODEL)
    print(f"Saved best model ({best_name}, test accuracy {best_acc:.4f}) to {MODEL.name}")


def predict(text):
    model = joblib.load(MODEL)
    spam_prob = model.predict_proba([text])[0][1]
    print(f"{'SPAM' if spam_prob >= 0.5 else 'HAM'} (spam probability {spam_prob:.2f})")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "train":
        train()
    elif len(sys.argv) >= 3 and sys.argv[1] == "predict":
        predict(" ".join(sys.argv[2:]))
    else:
        print(__doc__)
