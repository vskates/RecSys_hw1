import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def booster(seed, iterations=75):
    return HistGradientBoostingClassifier(max_iter=iterations, max_leaf_nodes=15,
                                          l2_regularization=1, early_stopping=False,
                                          random_state=seed)


def neighbors(vectors, k):
    # Точный cosine top-k блоками. При равном скоре сохраняется порядок ID каталога.
    blocks = []
    for start in range(0, vectors.shape[0], 128):
        scores = vectors[start:start + 128] @ vectors.T
        if hasattr(scores, "toarray"):
            scores = scores.toarray()
        scores[np.arange(len(scores)), start + np.arange(len(scores))] = -np.inf
        order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        for ids, vals in zip(order, np.take_along_axis(scores, order, axis=1)):
            blocks.append(ids[vals > 0])
    return blocks


def pair_cos(matrix, a, b):
    values = []
    for start in range(0, len(a), 2048):
        sl = slice(start, start + 2048)
        p, q = matrix[a[sl]], matrix[b[sl]]
        if hasattr(p, "multiply"):
            values.extend(p.multiply(q).sum(1).A1)
        else:
            values.extend(np.einsum("ij,ij->i", p, q))
    return np.array(values)


def build_pairs(meta, histories, k, seed):
    positive = [(i, u) for u, hist in enumerate(histories) for i, v in hist.items() if v == 1]
    i, u = np.array(positive).T
    matrix = csr_matrix((np.ones(len(i), dtype="f"), (i, u)), shape=(len(meta), len(histories)))
    cf = normalize(matrix)
    title = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                            max_features=40000, dtype=np.float32).fit_transform(meta.title)
    vec = normalize(TruncatedSVD(64, random_state=seed).fit_transform(title))
    rows = []
    for anchor, (collab, content) in enumerate(zip(neighbors(cf, k), neighbors(vec, k))):
        ranks = {}
        for ids in (collab, content):
            for rank, item in enumerate(ids, 1):
                ranks[item] = ranks.get(item, 0.) + 1 / (60 + rank)
        rows.extend((anchor, item, score) for item, score in ranks.items())
    pairs = pd.DataFrame(rows, columns=["anchor", "item", "rrf"])
    a, b = pairs.anchor.to_numpy(), pairs.item.to_numpy()
    pairs["title_cos"] = pair_cos(title, a, b)
    pairs["title_svd"] = pair_cos(vec, a, b)
    pairs["cf_cos"] = pair_cos(cf, a, b)
    pairs["log_views"] = np.log1p(meta.views.to_numpy()[b])
    pairs["like_rate"] = ((meta.likes + 1) / (meta.views + 2)).to_numpy()[b]
    # Текст статьи задаёт независимую автоматическую разметку для признаков заголовка.
    body = TfidfVectorizer(sublinear_tf=True, min_df=2, max_df=.65, max_features=50000,
                           dtype=np.float32).fit_transform(meta.body)
    semantic = normalize(TruncatedSVD(64, random_state=seed).fit_transform(body))
    pairs["label"] = (pair_cos(body, a, b) >= .055) & (pair_cos(semantic, a, b) >= .35)
    return pairs


RELEVANCE = ["title_cos", "title_svd", "cf_cos", "rrf"]
ATTRACTION = RELEVANCE + ["rel", "log_views", "like_rate"]


def relevance(pairs, seed):
    a, b = pairs.anchor.to_numpy(), pairs.item.to_numpy()
    keys, inverse = np.unique(np.minimum(a, b) * (max(max(a), max(b)) + 1) + np.maximum(a, b),
                              return_inverse=True)
    folds = np.random.default_rng(seed).permutation(len(keys))[inverse] % 3
    scores = np.zeros(len(a))
    for fold in range(3):
        hold = folds == fold
        model = booster(seed).fit(pairs.loc[~hold, RELEVANCE], pairs.label[~hold])
        scores[hold] = model.predict_proba(pairs.loc[hold, RELEVANCE])[:, 1]
    return scores
