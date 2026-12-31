"""
NLP — N-Gram Language Feature Extraction (Unigrams, Bigrams & Trigrams)
=======================================================================
Replaces the empty placeholder file with a beginner-friendly demonstration of
extracting Unigrams (1-word), Bigrams (2-word), and Trigrams (3-word) features
using Scikit-learn's CountVectorizer (works 100% offline).

Run directly in Spyder (F5) or via terminal:
    python ngram_demo.py
"""

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

# 1. Sample sentences about Data Science
corpus = [
    "Data science turns raw data into useful insights",
    "Machine learning learns patterns from historical data",
    "Natural language processing helps computers understand text data",
]

print("=== INPUT TEXT CORPUS ===")
for idx, sentence in enumerate(corpus, start=1):
    print(f"Doc {idx}: {sentence}")

# 2. Extract Unigrams (1-gram), Bigrams (2-gram), and Trigrams (3-gram)
for label, ngram_range in [
    ("Unigrams (1-word)", (1, 1)),
    ("Bigrams (2-word)", (2, 2)),
    ("Trigrams (3-word)", (3, 3)),
]:
    vectorizer = CountVectorizer(ngram_range=ngram_range)
    matrix = vectorizer.fit_transform(corpus)
    feature_names = vectorizer.get_feature_names_out()

    print(f"\n=== {label} (Total unique features: {len(feature_names)}) ===")
    print("Sample N-Grams:", list(feature_names[:8]))

# 3. Show a Bag-of-Bigrams table (Document-Term Matrix)
bigram_vec = CountVectorizer(ngram_range=(2, 2))
bigram_matrix = bigram_vec.fit_transform(corpus)
bigram_df = pd.DataFrame(
    bigram_matrix.toarray(),
    columns=bigram_vec.get_feature_names_out(),
    index=["Doc 1", "Doc 2", "Doc 3"],
)
print("\n=== BIGRAM DOCUMENT-TERM MATRIX (FIRST 6 COLUMNS) ===")
print(bigram_df.iloc[:, :6])
