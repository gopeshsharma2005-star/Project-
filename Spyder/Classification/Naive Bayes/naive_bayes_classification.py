from sklearn.datasets import load_breast_cancer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB, GaussianNB, MultinomialNB
from sklearn.pipeline import make_pipeline

# 1. Gaussian Naive Bayes (continuous features)
cancer = load_breast_cancer(as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    cancer.data, cancer.target, test_size=0.20, random_state=42, stratify=cancer.target
)

gnb = GaussianNB()
gnb.fit(X_train, y_train)
y_pred = gnb.predict(X_test)
print("GaussianNB Accuracy (Breast Cancer):", round(accuracy_score(y_test, y_pred), 4))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# 2. Multinomial & Bernoulli Naive Bayes (text spam/ham example)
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
labels = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]

msg_train, msg_test, lbl_train, lbl_test = train_test_split(
    messages, labels, test_size=0.25, random_state=42, stratify=labels
)

mnb = make_pipeline(CountVectorizer(), MultinomialNB(alpha=1.0))
mnb.fit(msg_train, lbl_train)
print("\nMultinomialNB Accuracy (Spam Demo):", round(accuracy_score(lbl_test, mnb.predict(msg_test)), 4))

bnb = make_pipeline(CountVectorizer(binary=True), BernoulliNB(alpha=1.0))
bnb.fit(msg_train, lbl_train)
print("BernoulliNB Accuracy (Spam Demo):", round(accuracy_score(lbl_test, bnb.predict(msg_test)), 4))
