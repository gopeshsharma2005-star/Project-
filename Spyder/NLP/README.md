# Natural Language Processing (NLP) Foundations

Replaces the original empty placeholder files (`N-Gram/types` and `Stemming Algorithms/Porter Stemmer/model`) with runnable, offline beginner demonstrations of two foundational NLP preprocessing techniques.

## Included Scripts

| Script | Concept | Library | Status |
| :--- | :--- | :--- | :---: |
| [`N-Gram/ngram_demo.py`](./N-Gram/ngram_demo.py) | Extracting **Unigrams (1-word)**, **Bigrams (2-word)**, and **Trigrams (3-word)** into a Document-Term Matrix | `scikit-learn` (`CountVectorizer`) | Runnable offline |
| [`Stemming Algorithms/Porter Stemmer/porter_stemmer_demo.py`](./Stemming%20Algorithms/Porter%20Stemmer/porter_stemmer_demo.py) | Reducing inflected words (`running`, `runs`, `prediction`, `predicting`) to root stems | `nltk` (`PorterStemmer`) | Runnable offline |

## Quick Concept Notes
- **N-Grams:** Single words (unigrams) lose phrase order — `"not good"` looks like `"good"`! Bigrams (`"not good"`) and trigrams preserve local word context for text classification (like Naive Bayes spam filtering).
- **Porter Stemming:** A fast rule-based algorithm that chops common English suffixes (`-ing`, `-ed`, `-s`, `-ation`) so related words share a single root token. *(Limitation: stems aren't always real dictionary words, e.g., `"studies"` → `"studi"`; lemmatization produces real dictionary words at slightly higher compute cost.)*
