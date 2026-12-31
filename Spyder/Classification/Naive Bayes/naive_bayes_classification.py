"""
Naive Bayes Classification (Gaussian, Multinomial & Bernoulli) — Beginner-Friendly
==================================================================================
Demonstrates ALL THREE classic Naive Bayes variants on the exact type of data
each variant was designed for:
  1. GaussianNB     -> Continuous measurements (Breast Cancer dataset)
  2. MultinomialNB  -> Word counts / frequency data (Simple Spam vs Ham messages)
  3. BernoulliNB    -> Binary yes/no presence features (Word present = 1 / absent = 0)

Run directly in Spyder (F5) or via terminal:
    python naive_bayes_classification.py
"""

# 1. Import required libraries
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB, GaussianNB, MultinomialNB
from sklearn.pipeline import Pipeline

# =====================================================================
# PART 1: GAUSSIAN NAIVE BAYES (Continuous Numeric Features)
# =====================================================================
print("=== PART 1: GAUSSIAN NAIVE BAYES (BREAST CANCER DATASET) ===")
cancer = load_breast_cancer(as_frame=True)
X = cancer.data
y = cancer.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

gnb = GaussianNB()
gnb.fit(X_train, y_train)
y_pred_g = gnb.predict(X_test)
y_prob_g = gnb.predict_proba(X_test)[:, 1]

print(f"Accuracy  : {accuracy_score(y_test, y_pred_g):.4f}")
print(f"Precision : {precision_score(y_test, y_pred_g):.4f}")
print(f"Recall    : {recall_score(y_test, y_pred_g):.4f}")
print(f"F1-Score  : {f1_score(y_test, y_pred_g):.4f}")
print(f"ROC-AUC   : {roc_auc_score(y_test, y_prob_g):.4f}")
print(f"PR-AUC    : {average_precision_score(y_test, y_prob_g):.4f}")
print(f"Log Loss  : {log_loss(y_test, y_prob_g):.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred_g, target_names=cancer.target_names))

# =====================================================================
# PART 2 & 3: MULTINOMIAL NB (Word Counts) & BERNOULLI NB (Binary Presence)
# =====================================================================
# Small educational SMS spam/ham corpus (clearly labeled teaching example)
messages = [
    "win free cash prize now click link",
    "congratulations you won a free lottery ticket claim now",
    "urgent free offer claim your cash reward today",
    "exclusive discount win free gift card click here",
    "free entry in weekly cash competition reply win",
    "limited time offer get free bonus cash now",
    "claim your prize money urgent free voucher",
    "win brand new phone free click offer link",
    "hey are we still meeting for lunch today",
    "please send me the python assignment notes before class",
    "can you call me when you reach home tonight",
    "great job on the presentation see you tomorrow",
    "let us review the project dataset after dinner",
    "happy birthday hope you have a wonderful day",
    "reminder team meeting starts at 10 am tomorrow",
    "thanks for helping me debug the pandas notebook",
]
# 1 = Spam, 0 = Ham (normal message)
labels = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]

msg_train, msg_test, lbl_train, lbl_test = train_test_split(
    messages, labels, test_size=0.25, random_state=42, stratify=labels
)

# MultinomialNB uses word COUNTS (CountVectorizer default)
mnb_pipe = Pipeline(
    steps=[
        ("vectorizer", CountVectorizer()),
        ("mnb", MultinomialNB(alpha=1.0)),  # alpha=1.0 is Laplace smoothing
    ]
)
mnb_pipe.fit(msg_train, lbl_train)
mnb_pred = mnb_pipe.predict(msg_test)

print("=== PART 2: MULTINOMIAL NAIVE BAYES (WORD COUNTS — SPAM DEMO) ===")
print(f"Test Accuracy : {accuracy_score(lbl_test, mnb_pred):.4f}")
print(f"Test F1-Score : {f1_score(lbl_test, mnb_pred):.4f}")

# BernoulliNB uses BINARY word presence (binary=True -> 1 if word appears, else 0)
bnb_pipe = Pipeline(
    steps=[
        ("vectorizer", CountVectorizer(binary=True)),
        ("bnb", BernoulliNB(alpha=1.0)),
    ]
)
bnb_pipe.fit(msg_train, lbl_train)
bnb_pred = bnb_pipe.predict(msg_test)

print("\n=== PART 3: BERNOULLI NAIVE BAYES (BINARY WORD PRESENCE — SPAM DEMO) ===")
print(f"Test Accuracy : {accuracy_score(lbl_test, bnb_pred):.4f}")
print(f"Test F1-Score : {f1_score(lbl_test, bnb_pred):.4f}")

sample_texts = [
    "claim your free cash prize now",
    "let us finish the python homework tomorrow",
]
print("\nSample Predictions (MultinomialNB):")
for text, pred in zip(sample_texts, mnb_pipe.predict(sample_texts)):
    print(f"  '{text}' -> {'SPAM' if pred == 1 else 'HAM'}")

# Visualize GaussianNB Confusion Matrix
fig, ax = plt.subplots(figsize=(6, 4.5))
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred_g, display_labels=cancer.target_names, cmap="Blues", ax=ax
)
ax.set_title("Gaussian Naive Bayes — Breast Cancer Confusion Matrix")
plt.tight_layout()
plt.show()
