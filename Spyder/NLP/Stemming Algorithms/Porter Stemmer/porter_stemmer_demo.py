from nltk.stem import PorterStemmer

stemmer = PorterStemmer()

words = ["running", "runs", "learning", "learned", "studies", "studying", "predicting", "prediction"]

for word in words:
    print(f"{word:<12} -> {stemmer.stem(word)}")
