from sklearn.feature_extraction.text import CountVectorizer

corpus = [
    "Data science turns raw data into useful insights",
    "Machine learning learns patterns from historical data",
    "Natural language processing helps computers understand text data",
]

# Extract Unigrams, Bigrams, and Trigrams
for name, ngram_range in [("Unigrams", (1, 1)), ("Bigrams", (2, 2)), ("Trigrams", (3, 3))]:
    vec = CountVectorizer(ngram_range=ngram_range)
    vec.fit(corpus)
    print(f"{name} ({len(vec.get_feature_names_out())}):", list(vec.get_feature_names_out()[:6]))
