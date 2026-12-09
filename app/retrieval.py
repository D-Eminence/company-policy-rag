import logging
import math
import os
import re
from collections import Counter

import numpy as np

log = logging.getLogger("retrieval")

STOPWORDS = set(
    "a an and are as at be by can do does for from how i if in is it me my of on or "
    "the to what when which who will with you your".split()
)


def tokenize(text):
    """Split text into lower-case words, dropping filler words and trimming plurals."""
    tokens = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in STOPWORDS:
            continue
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        tokens.append(word)
    return tokens


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.tokens = [tokenize(d) for d in docs]
        self.avg_len = sum(len(t) for t in self.tokens) / len(self.tokens)
        self.term_counts = [Counter(t) for t in self.tokens]
        doc_freq = Counter()
        for t in self.tokens:
            doc_freq.update(set(t))
        n = len(docs)
        self.idf = {w: math.log(1 + (n - df + 0.5) / (df + 0.5)) for w, df in doc_freq.items()}

    def scores(self, query):
        query_words = tokenize(query)
        out = []
        for counts, toks in zip(self.term_counts, self.tokens):
            score = 0.0
            for w in query_words:
                f = counts.get(w, 0)
                if f:
                    norm = f + self.k1 * (1 - self.b + self.b * len(toks) / self.avg_len)
                    score += self.idf[w] * f * (self.k1 + 1) / norm
            out.append(score)
        return out


class Embedder:
    """Turns text into a vector: a list of 384 numbers that captures its meaning.
    Texts that mean similar things get similar numbers."""

    def __init__(self, model_name="BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding   # imported here so keyword-only mode works without it

        self.model = TextEmbedding(model_name)   # downloads about 70 MB the first time

    def embed_passages(self, texts):
        vectors = np.array(list(self.model.passage_embed(texts)))
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)   # make each vector length 1

    def embed_query(self, text):
        vector = np.array(list(self.model.query_embed(text)))[0]
        return vector / np.linalg.norm(vector)


class Retriever:
    def __init__(self, chunks, embedder=None):
        self.chunks = chunks
        texts = [c.search_text() for c in chunks]
        self.bm25 = BM25(texts)
        self.embedder = embedder
        self.vectors = embedder.embed_passages(texts) if embedder else None

    def search(self, query, k=6):
        rankings = []   # one ordered list of chunk positions per search method

        # 1) keyword ranking: best score first; skip chunks sharing no word with the question
        keyword_scores = self.bm25.scores(query)
        by_keywords = sorted(range(len(self.chunks)), key=lambda i: keyword_scores[i], reverse=True)
        rankings.append([i for i in by_keywords if keyword_scores[i] > 0])

        # 2) meaning ranking: closest vectors first
        if self.embedder is not None:
            similarity = self.vectors @ self.embedder.embed_query(query)
            rankings.append(sorted(range(len(self.chunks)), key=lambda i: similarity[i], reverse=True))

        # 3) merge with Reciprocal Rank Fusion: each ranking gives 1 / (60 + position) points
        points = Counter()
        for ranking in rankings:
            for position, i in enumerate(ranking):
                points[i] += 1 / (60 + position + 1)

        best = [i for i, _ in points.most_common(k)]
        return [self.chunks[i] for i in best]

    @property
    def mode(self):
        return "keywords + embeddings" if self.embedder else "keywords only"


def build_retriever(chunks):
    """Use embeddings if the model loads; otherwise warn and fall back to keywords only."""
    if os.getenv("EMBEDDINGS", "on").lower() in ("off", "0", "false", "no"):
        log.warning("EMBEDDINGS is off: using keyword search only.")
        return Retriever(chunks)
    try:
        return Retriever(chunks, Embedder(os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")))
    except Exception as error:   # for example: no internet for the first model download
        log.warning("Embedding model could not be loaded (%s). Using keyword search only.", error)
        return Retriever(chunks)