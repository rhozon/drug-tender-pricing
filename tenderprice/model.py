"""Chance of winning at a price: a classifier that can only fall as the price rises."""
import lightgbm as lgb
import numpy as np
import pandas as pd

FEATURES = ["log_price", "log_quantity", "ref_ratio", "spread", "log_wins", "usual_bidders", "drift",
            "usual_cut", "small_only", "framework", "auction", "federal", "municipal", "region"]
REGIONS = ["N", "NE", "CO", "SE", "S"]
LOW, HIGH = np.log(0.25), np.log(4.0)  # tested prices, relative to the market price


def usable(items):
    """Awarded items with a market price, a known ceiling and prices that are not unit mistakes."""
    m = items["market"]
    ok = (items["status"] == "Homologado") & (m > 0) & (items["reference"] > 0) & (items["quantity"] > 0)
    ok &= items["best"].between(m / 20, m * 20) & items["reference"].between(m / 20, m * 20)
    return items[ok]


def rival(items, bids, seed):
    """Stand in for one accepted bidder drawn at random; return its price and the best of the others.

    The best of the others is infinite when nobody else was accepted.
    """
    rng = np.random.default_rng(seed)
    b = bids[bids["item"].isin(items["item"])]
    b = b.iloc[rng.permutation(len(b))].drop_duplicates("item").set_index("item")["price"]
    own = items["item"].map(b).values
    best, second = items["best"].values, items["second"].fillna(np.inf).values
    return own, np.where(own <= best, second, best)


def wins(price, rival_best, ceiling):
    """The rule of the tender: below every accepted rival and not above the reference value."""
    return (price < rival_best) & (price <= ceiling)


def matrix(items, price):
    """Model inputs. `price` is what the supplier would quote, in the item's unit."""
    ref = np.where(items["sealed"], np.nan, items["reference"] / items["market"])
    return pd.DataFrame({
        "log_price": np.log(price / items["market"].values),
        "log_quantity": np.log10(items["quantity"].values),
        "ref_ratio": np.log(ref),
        "spread": items["spread"].values,
        "log_wins": np.log10(items["past_wins"].values),
        "usual_bidders": items["usual_bidders"].values,
        "drift": items["drift"].values,
        "usual_cut": items["usual_cut"].values,
        "small_only": items["small_only"].values.astype(float),
        "framework": items["framework"].values.astype(float),
        "auction": items["auction"].values.astype(float),
        "federal": (items["sphere"] == "F").values.astype(float),
        "municipal": (items["sphere"] == "M").values.astype(float),
        "region": items["region"].map({r: i for i, r in enumerate(REGIONS)}).values.astype(float),
    }, columns=FEATURES)


def training_rows(items, bids, seed, per_item=4):
    """Prices are drawn without looking at the bids, so the label answers 'what if I quoted this'."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for k in range(per_item):
        _, r = rival(items, bids, seed * 100 + k)
        price = items["market"].values * np.exp(rng.uniform(LOW, HIGH, len(items)))
        xs.append(matrix(items, price))
        ys.append(wins(price, r, items["reference"].values).astype(int))
    return pd.concat(xs, ignore_index=True), np.concatenate(ys)


PARAMS = dict(objective="binary", learning_rate=0.08, num_leaves=31, min_data_in_leaf=400,
              feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
              monotone_constraints=[-1] + [0] * (len(FEATURES) - 1),
              verbose=-1, num_threads=6, deterministic=True, force_row_wise=True)


def fit(train, valid, bids, seed=7, rounds=600):
    x, y = training_rows(train, bids, seed)
    xv, yv = training_rows(valid, bids, seed + 1)
    return lgb.train(dict(PARAMS, seed=seed), lgb.Dataset(x, y), rounds, valid_sets=[lgb.Dataset(xv, yv)],
                     callbacks=[lgb.early_stopping(30, verbose=False)])


def hide_above_ceiling(items, price, p):
    """A public reference value is a known ceiling: above it there is no chance."""
    return np.where(~items["sealed"].values & (price > items["reference"].values), 0.0, p)


def chance(model, items, price):
    return hide_above_ceiling(items, price, model.predict(matrix(items, price), num_threads=6))


class ProductHistory:
    """Baseline: share of the product's own past items that a price would have won.

    Products with little history lean on all products together.
    """

    def __init__(self, train, bids, seed=7, strength=20):
        _, r = rival(train, bids, seed)
        cut = np.log(np.minimum(r, train["reference"].values) / train["market"].values)
        self.all, self.strength = np.sort(cut), strength
        self.by = {k: np.sort(cut[i]) for k, i in train.groupby(["code", "unit"]).indices.items()}

    def chance(self, items, price):
        z = np.log(price / items["market"].values)
        base = 1 - np.searchsorted(self.all, z, "right") / len(self.all)
        out = base.copy()
        for k, i in items.groupby(["code", "unit"]).indices.items():
            v = self.by.get(k)
            if v is not None:
                above = len(v) - np.searchsorted(v, z[i], "right")
                out[i] = (above + self.strength * base[i]) / (len(v) + self.strength)
        return hide_above_ceiling(items, price, out)
