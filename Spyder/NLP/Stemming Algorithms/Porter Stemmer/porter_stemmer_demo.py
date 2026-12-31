"""
NLP — Porter Stemmer Demo (Text Normalization)
==============================================
Replaces the empty placeholder file with a clean beginner-friendly demo of
the Porter Stemming Algorithm using `nltk` (installed in Anaconda, requires
zero external corpus downloads).

Run directly in Spyder (F5) or via terminal:
    python porter_stemmer_demo.py
"""

from nltk.stem import PorterStemmer

# 1. Initialize the Porter Stemmer
stemmer = PorterStemmer()

# 2. Sample words with different suffixes (plurals, tenses, derivations)
words = [
    "running",
    "runs",
    "ran",
    "learning",
    "learned",
    "learner",
    "studies",
    "studying",
    "studied",
    "predicting",
    "prediction",
    "predictions",
    "fairly",
    "happiness",
    "generously",
]

# 3. Apply stemming and print before -> after table
print("=== PORTER STEMMER: BEFORE VS AFTER ===")
print(f"{'Original Word':<15} -> {'Stemmed Root'}")
print("-" * 32)
for word in words:
    print(f"{word:<15} -> {stemmer.stem(word)}")

# 4. Stem an entire sentence
sentence = "Data scientists are analyzing datasets and building predictive models"
tokens = sentence.lower().split()
stemmed_sentence = " ".join(stemmer.stem(token) for token in tokens)

print("\nOriginal Sentence :", sentence)
print("Stemmed Sentence  :", stemmed_sentence)
