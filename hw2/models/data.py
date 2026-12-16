import csv
import gzip
import heapq
import json
from collections import Counter

import numpy as np
import pandas as pd


def ratings(field):
    return json.loads(field.replace("'", '"'))


def read_sample(folder, n_users, seed):
    rng = np.random.default_rng(seed)
    sample, all_items = [], set()
    counts = Counter()
    csv.field_size_limit(100_000_000)
    with gzip.open(folder / "user_ratings.gz", "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            train, test = ratings(row["trainRatings"]), ratings(row["testRatings"])
            all_items.update(train)
            all_items.update(test)
            counts.update(users=1, train=len(train), test=len(test))
            if len(train) < 10:
                continue
            counts["eligible"] += 1
            priority = rng.random()
            if len(sample) < n_users or priority < -sample[0][0]:
                entry = (-priority, row["userId"], train, row["testRatings"])
                if len(sample) < n_users:
                    heapq.heappush(sample, entry)
                else:
                    heapq.heapreplace(sample, entry)
    counts["items"] = len(all_items)
    return [s[1:] for s in sorted(sample, key=lambda x: x[1])], counts


def split_train(sample, seed):
    rng = np.random.default_rng(seed)
    partitions = []
    for _, train, _ in sample:
        keys = sorted(train)
        order = rng.permutation(len(keys))
        parts = np.split(order, [7 * len(keys) // 10, 9 * len(keys) // 10])
        partitions.append(tuple({keys[i]: train[keys[i]] for i in p} for p in parts))
    return partitions


def catalog(folder, parts, limit):
    views, likes = Counter(), Counter()
    for history, _, _ in parts:
        views.update(history.keys())
        likes.update(k for k, v in history.items() if v == 1)
    with gzip.open(folder / "item_meta.gz", "rt", encoding="utf-8", newline="") as stream:
        meta = [(r["itemId"], r["title"].strip(), r["content"][:2500].strip())
                for r in csv.DictReader(stream) if r["itemId"] in likes
                and len(r["title"].split()) >= 3 and len(r["content"].split()) >= 10]
    frame = pd.DataFrame(meta, columns=["id", "title", "body"]).drop_duplicates("id")
    frame["views"] = frame.id.map(views)
    frame["likes"] = frame.id.map(likes)
    return frame.sort_values(["likes", "id"], ascending=[False, True]).head(limit).reset_index(drop=True)


def encode(records, index):
    return {index[k]: v for k, v in records.items() if k in index and v in (0, 1)}
