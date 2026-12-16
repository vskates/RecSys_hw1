import numpy as np
import pandas as pd
from .lists import ATTRACTION, booster


def lists_by_anchor(pairs, n_items):
    result = [np.empty(0, dtype=int) for _ in range(n_items)]
    for anchor, group in pairs.groupby("anchor", sort=False):
        result[anchor] = group.index.to_numpy()
    return result


def anchors(history, limit, seed, uid):
    positive = sorted(i for i, v in history.items() if v == 1)
    if len(positive) <= limit:
        return positive
    return np.random.default_rng([seed, uid]).choice(positive, limit, replace=False)


def dcg(hits):
    return np.dot(hits, 1 / np.log2(np.arange(len(hits)) + 2))


def metric(ids, truth, k):
    hits = np.isin(ids[:k], list(truth))
    return dcg(hits) / dcg(np.ones(min(k, len(truth)))), hits.sum() / len(truth)


class Ranker:
    def __init__(self, pairs, n_items, threshold, max_anchors, seed):
        self.seed, self.limit = seed, max_anchors
        self.ids = pairs.item.to_numpy()
        self.x = pairs[ATTRACTION].to_numpy()
        self.rel, self.rrf = pairs.rel.to_numpy(), pairs.rrf.to_numpy()
        self.raw = lists_by_anchor(pairs, n_items)
        self.kept = lists_by_anchor(pairs[pairs.rel >= threshold], n_items)

    def groups(self, uid, hist, filtered=True):
        lists = self.kept if filtered else self.raw
        return [lists[i] for i in anchors(hist, self.limit, self.seed, uid)]

    def observed(self, users, histories, targets):
        for u in users:
            obs = targets[u]
            for group in self.groups(u, histories[u]):
                rows = [r for r in group if self.ids[r] in obs and self.ids[r] not in histories[u]]
                if rows:
                    yield np.asarray(rows), np.array([obs[self.ids[r]] for r in rows])

    def fit_pairs(self, users, histories, targets):
        groups = list(self.observed(users, histories, targets))
        rows, y = map(np.concatenate, zip(*groups))
        model = booster(self.seed).fit(self.x[rows], y)
        self.attr = model.predict_proba(self.x)[:, 1]
        return np.bincount(y, minlength=2)

    def pool(self, uid, hist, filtered=True):
        groups = self.groups(uid, hist, filtered)
        rows = np.concatenate(groups) if groups else np.empty(0, dtype=int)
        rows = rows[~np.isin(self.ids[rows], list(hist))]
        ids, inv, counts = np.unique(self.ids[rows], return_inverse=True, return_counts=True)
        columns = []
        scores_by_pair = (self.rrf, self.rel, self.attr) if hasattr(self, "attr") else (self.rrf, self.rel)
        for scores in scores_by_pair:
            best = np.zeros(len(ids))
            np.maximum.at(best, inv, scores[rows])
            columns.append(best)
        return ids, np.column_stack([*columns, counts])

    def fit_final(self, users, histories, targets):
        features, labels = [], []
        for u in users:
            ids, x = self.pool(u, histories[u])
            mask = np.isin(ids, list(targets[u]))
            if mask.any():
                features.append(x[mask])
                labels.extend(targets[u][i] for i in ids[mask])
        self.final = booster(self.seed).fit(np.vstack(features), labels)
        return np.bincount(labels, minlength=2)

    def group_eval(self, histories, targets):
        result, no_positive = [], 0
        for rows, y in self.observed(range(len(histories)), histories, targets):
            if not y.any():
                no_positive += 1
                continue
            denom = dcg(np.ones(min(10, int(y.sum()))))
            scores = [dcg(y[np.lexsort((self.ids[rows], -s[rows]))[:10]]) / denom
                      for s in (self.rel, self.attr)]
            result.append([*scores, bool((y == 0).any())])
        return pd.DataFrame(result, columns=["Релевантность", "Аттрактивность", "Обе оценки"]), no_positive


def evaluate(ranker, histories, targets, popular, k, mode):
    rows = []
    for u, truth in enumerate(targets):
        if not truth:
            continue
        hist = histories[u]
        if mode == "validation":
            orders = []
            for filtered in (False, True):
                ids, x = ranker.pool(u, hist, filtered)
                orders.append(ids[np.lexsort((ids, -x[:, 0]))])
        else:
            raw_ids, raw_x = ranker.pool(u, hist, filtered=False)
            ids, x = ranker.pool(u, hist)
            final = ranker.final.predict_proba(x)[:, 1] if len(ids) else []
            orders = [popular[~np.isin(popular, list(hist))],
                      raw_ids[np.lexsort((raw_ids, -raw_x[:, 1]))],
                      ids[np.lexsort((ids, -x[:, 1]))], ids[np.lexsort((ids, -x[:, 2]))],
                      ids[np.lexsort((ids, -np.asarray(final)))]]
        rows.append([metric(order, truth, k) for order in orders])
    return np.mean(rows, axis=0)
