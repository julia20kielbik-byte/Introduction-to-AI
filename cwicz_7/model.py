import numpy as np
from collections import defaultdict


class NaiveBayesClassifier:
    def __init__(self, alpha: float = 1.0):
        self.alpha = float(alpha)
        self.class_priors = {}
        self.word_probs = {}
        self.vocab = set()

    def fit(self, X_texts, y):
        class_counts = defaultdict(int)
        word_counts = defaultdict(lambda: defaultdict(int))
        total_words = defaultdict(int)

        for text, label in zip(X_texts, y):
            class_counts[label] += 1
            words = text.split()
            for w in words:
                word_counts[label][w] += 1
                total_words[label] += 1
                self.vocab.add(w)

        total_samples = len(y)
        self.class_priors = {c: class_counts[c] / total_samples for c in class_counts}

        V = len(self.vocab)
        self.word_probs = {}
        for c in class_counts:
            denom = total_words[c] + self.alpha * V
            probs_c = {}
            for w in self.vocab:
                probs_c[w] = (word_counts[c][w] + self.alpha) / denom
            self.word_probs[c] = probs_c

        return self

    def predict(self, X_texts):
        preds = []
        for text in X_texts:
            words = text.split()
            best_c = None
            best_score = None
            for c, prior in self.class_priors.items():
                score = np.log(prior)
                wp = self.word_probs[c]
                for w in words:
                    if w in self.vocab:
                        score += np.log(wp[w])
                if best_score is None or score > best_score:
                    best_score = score
                    best_c = c
            preds.append(best_c)
        return preds
