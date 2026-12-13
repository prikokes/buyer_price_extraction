import json
import re
import numpy as np
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from src.model.rules import PATTERN


class CandidateRanker:
    def __init__(self, c=4, char_ngram=(2,5), word_ngram=(1,2), char_features=180000, word_features=100000, min_df=3, word_min_df=2, max_iter=300):
        self.pipeline = Pipeline([
            ("features", FeatureUnion([
                ("char", TfidfVectorizer(analyzer="char", ngram_range=tuple(char_ngram), min_df=min_df, max_features=char_features, sublinear_tf=True)),
                ("word", TfidfVectorizer(ngram_range=tuple(word_ngram), min_df=word_min_df, max_features=word_features, sublinear_tf=True))])),
            ("classifier", LogisticRegression(C=c, max_iter=max_iter, solver="liblinear"))])

    @staticmethod
    def candidates(frame):
        texts, labels, mapping, values = [], [], [], []
        for row_id, row in enumerate(frame.itertuples()):
            messages = json.loads(row.payload)
            for i, message in enumerate(messages):
                if message["side"]:
                    continue
                text = message["text"]
                for match in PATTERN.finditer(text):
                    value = match.group().strip()
                    context = (row.vertical + " " +
                               " ".join(("SELLER " if m["side"] else "BUYER ") + m["text"] for m in messages[max(0,i-1):i])[-200:] +
                               " BUYER " + text[max(0,match.start()-120):match.start()] +
                               " PRICE " + value + " ENDPRICE " + text[match.end():match.end()+120])
                    texts.append(context)
                    labels.append(int(value == getattr(row,"target","NONE")))
                    mapping.append(row_id)
                    values.append(value)
        return texts, np.array(labels), mapping, values

    def fit(self, frame):
        texts, labels, _, _ = self.candidates(frame)
        self.pipeline.fit(texts, labels)
        return self

    def predict_candidates(self, frame):
        texts, _, mapping, values = self.candidates(frame)
        result = [("NONE", -1e9) for _ in range(len(frame))]
        if not texts:
            return result
        scores = self.pipeline.decision_function(texts)
        for row, value, score in zip(mapping, values, scores):
            if score > result[row][1]:
                result[row] = (value, float(score))
        return result
