"""Run the whole study and write results/study.json and results/model.txt."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from tenderprice import data, decide, model

OUT = Path(__file__).resolve().parents[1] / "results"
# The source has no catalogue code for items published from late April to September 2026.
LAST = "2026-04-01"
VALID, TEST = "2025-10-01", "2026-01-01"
COSTS = (0.6, 0.75, 0.9)
DRAWS = 5


def splits(u):
    train = u[(u["published"] < VALID) & (u["decided"] < TEST)]
    valid = u[(u["published"] >= VALID) & (u["published"] < TEST) & (u["decided"] < TEST)]
    return train, valid, u[u["published"] >= TEST]


def describe(items):
    won = items[(items["status"] == "Homologado") & (items["best"] > 0)]
    public = won[~won["sealed"] & (won["reference"] > 0)]
    two = won[won["second"] > 0]
    offer = won[won["first_offer"] > 0]
    u = model.usable(won)
    groups = pd.cut(u["bidders"], [0, 1, 2, 4, 9, 1000], labels=["1", "2", "3-4", "5-9", "10+"])
    return dict(
        items=len(items), tenders=int(items["tender"].nunique()), awarded=len(won),
        products=int(items.groupby(["code", "unit"]).ngroups), accepted_bids=int(won["bidders"].sum()),
        usable=len(u), usable_products=int(u.groupby(["code", "unit"]).ngroups),
        price_to_reference=np.nanpercentile(public["best"] / public["reference"], [25, 50, 75]).tolist(),
        second_to_first=np.nanpercentile(two["second"] / two["best"], [25, 50, 75]).tolist(),
        one_bidder=float((won["bidders"] == 1).mean()),
        cheaper_refused=float((won["cheaper_refused"] > 0).mean()),
        final_to_lowest_first_offer=np.nanpercentile(offer["best"] / offer["first_offer"], [25, 50, 75]).tolist(),
        above_reference=float((public["best"] > public["reference"] * 1.0001).mean()),
        by_bidders=[dict(bidders=k, items=len(g), to_market=float((g["best"] / g["market"]).median()),
                         to_reference=float((g["best"] / g["reference"]).median()))
                    for k, g in u.groupby(groups, observed=True)])


def score(y, p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return dict(auc=float(roc_auc_score(y, p)), log_loss=float(log_loss(y, p)), brier=float(np.mean((y - p) ** 2)))


def reliability(y, p, edges=np.linspace(0, 1, 11)):
    k = np.clip(np.digitize(p, edges) - 1, 0, len(edges) - 2)
    return [dict(said=float(p[k == j].mean()), happened=float(y[k == j].mean()), n=int((k == j).sum()))
            for j in range(len(edges) - 1) if (k == j).sum() >= 50]


def quotes_grid(items, predictor):
    """Chance at every price of the grid plus the public reference value itself.

    The reference value is left out when it falls outside the prices the model was trained on.
    """
    ceiling = np.where(items["sealed"], 1.0, items["reference"] / items["market"])
    ceiling = np.where((ceiling < decide.GRID[0]) | (ceiling > decide.GRID[-1]), 1.0, ceiling)
    grid = np.column_stack([np.tile(decide.GRID, (len(items), 1)), ceiling])
    n, k = grid.shape
    big = items.iloc[np.repeat(np.arange(n), k)]
    return grid, predictor(big, grid.ravel() * big["market"].values).reshape(n, k)


def capped(items, ratio):
    """A quote relative to the market price, lowered to the public reference value when above it."""
    ceiling = np.where(items["sealed"], np.inf, items["reference"] / items["market"])
    return np.minimum(ratio, ceiling)


def rule_market(items, a):
    return capped(items, np.full(len(items), a))


def rule_reference(items, a, b):
    """A share of the reference value when it is public, a multiple of the market price when not."""
    return np.where(items["sealed"], b, a * items["reference"] / items["market"])


def sale_value(items):
    """Size of the sale at the market price; the largest 1% are held at the 99th percentile."""
    v = (items["market"] * items["quantity"]).values
    return np.minimum(v, np.quantile(v, 0.99))


def simple_rules(valid, bids, cost, weights):
    """Best constants on the validation months, for the same measure they are judged on."""
    m, ref = valid["market"].values, (valid["reference"] / valid["market"]).values
    rivals = [model.rival(valid, bids, 500 + d)[1] / m for d in range(DRAWS)]

    def earned(q, keep):
        q = np.where(q > cost, q, np.nan)
        return np.mean([np.average(decide.replay(q, cost, r, ref)[0][keep], weights=weights[keep]) for r in rivals])

    everything, sealed = np.ones(len(valid), bool), valid["sealed"].values
    grid = np.arange(0.5, 2.51, 0.02)
    a = max(grid, key=lambda g: earned(rule_market(valid, g), everything))
    share = max(np.arange(0.2, 1.001, 0.02), key=lambda g: earned(rule_reference(valid, g, 1), ~sealed))
    b = max(grid, key=lambda g: earned(rule_reference(valid, 1, g), sealed))
    return float(a), float(share), float(b)


def judge(q, cost, rivals, ref, w):
    return float(np.mean([np.average(decide.replay(q, cost, r, ref)[0], weights=w) for r in rivals]))


def money(test, valid, bids, predictors):
    """Replay every rule on the test months, counting items equally and by the size of the sale."""
    m, ref = test["market"].values, (test["reference"] / test["market"]).values
    rivals = [model.rival(test, bids, 900 + d)[1] / m for d in range(DRAWS)]
    everyone, tenders = test["best"].values / m, test["tender"].values
    chances = {k: quotes_grid(test, f) for k, f in predictors.items()}
    measures = {"item": (np.ones(len(valid)), np.ones(len(test))), "real": (sale_value(valid), sale_value(test))}
    out, fifths = [], []
    for cost in COSTS:
        smart = {k: decide.best_quote(p, cost, grid) for k, (grid, p) in chances.items()}
        for measure, (w_valid, w) in measures.items():
            a, share, b = simple_rules(valid, bids, cost, w_valid)
            rules = {"market": rule_market(test, 1.0), "tuned_market": rule_market(test, a),
                     "tuned_reference": rule_reference(test, share, b), **smart}
            tag, margin = dict(cost=cost, measure=measure), {}
            for k, q in rules.items():
                q = np.where(q > cost, q, np.nan)
                played = [decide.replay(q, cost, r, ref) for r in rivals]
                margin[k] = np.mean([x[0] for x in played], 0)
                won = np.mean([x[1] for x in played], 0)
                out.append(dict(tag, rule=k, margin=decide.interval(margin[k], tenders, w),
                                win_rate=float(np.average(won, weights=w)), quoted=float(np.isfinite(q).mean()),
                                quote_median=float(np.nanmedian(q)), newcomer=judge(q, cost, [everyone], ref, w),
                                rivals_cut_5=judge(q, cost, [r * 0.95 for r in rivals], ref, w),
                                rivals_cut_10=judge(q, cost, [r * 0.9 for r in rivals], ref, w)))
            best = np.mean([np.maximum(np.minimum(r * 0.9999, ref) - cost, 0) for r in rivals], 0)
            out.append(dict(tag, rule="perfect_knowledge", margin=decide.interval(best, tenders, w)))
            for other in ("tuned_market", "tuned_reference", "history"):
                out.append(dict(tag, rule=f"model_minus_{other}",
                                margin=decide.interval(margin["model"] - margin[other], tenders, w)))
            out.append(dict(tag, rule="constants", tuned_market=a, tuned_share=share, tuned_sealed=b))
            if cost == 0.75 and measure == "item":
                grid, p = chances["model"]
                expected = np.maximum(((grid - cost) * p).max(1), 0)
                fifth = pd.qcut(expected, 5, labels=False, duplicates="drop")
                fifths = [dict(fifth=int(j) + 1, expected=float(expected[fifth == j].mean()),
                               earned=float(margin["model"][fifth == j].mean()),
                               bidders=float(test["bidders"][fifth == j].median())) for j in np.unique(fifth)]
    high, v = test["best"].values > 2 * m, sale_value(test)
    tail = dict(items=float(high.mean()), value=float(v[high].sum() / v.sum()),
                quantity=float(test["quantity"][high].median()), quantity_others=float(test["quantity"][~high].median()))
    return out, fifths, tail


def entry(items):
    """How often items end without a winner, by how the public reference value sits against the market."""
    x = items[items["status"].isin(("Homologado",) + data.FAILED) & (items["market"] > 0) & ~items["sealed"]
              & (items["reference"] > 0)].copy()
    x["fail"] = x["status"].isin(data.FAILED).astype(float)
    x["ratio"] = x["reference"] / x["market"]
    x = x[x["ratio"].between(0.05, 20)]
    edges = [0, 0.7, 0.9, 1.1, 1.5, 2.5, 20.1]
    names = ["<0.7", "0.7-0.9", "0.9-1.1", "1.1-1.5", "1.5-2.5", ">2.5"]
    x["bin"] = pd.cut(x["ratio"], edges, labels=names, right=False)
    rows = []
    for name, g in x.groupby("bin", observed=True):
        rows.append(dict(ratio=name, items=len(g), failed=decide.interval(g["fail"].values, g["tender"]),
                         no_bids=float((g["status"] == "Deserto").mean())))
    # Same tender: items below the market price against the other items of that tender.
    x["low"] = (x["ratio"] < 0.9).astype(float)
    d = x[["low", "fail"]] - x.groupby("tender")[["low", "fail"]].transform("mean")
    codes = np.unique(x["tender"], return_inverse=True)[1]
    sxy, sxx = np.bincount(codes, d["low"] * d["fail"]), np.bincount(codes, d["low"] ** 2)
    w = np.random.default_rng(3).multinomial(len(sxx), np.full(len(sxx), 1 / len(sxx)), 400)
    b = (w @ sxy) / (w @ sxx)
    return dict(items=len(x), failed=float(x["fail"].mean()), bins=rows,
                same_tender=[float(sxy.sum() / sxx.sum()), *np.quantile(b, [0.025, 0.975]).tolist()],
                share_low=float(x["low"].mean()))


def main():
    items = pd.read_parquet(data.DATA / "items_table.parquet")
    bids = pd.read_parquet(data.DATA / "bids_table.parquet")
    items = items[items["published"] < LAST].reset_index(drop=True)
    u = model.usable(items)
    train, valid, test = splits(u)
    res = dict(describe=describe(items), entry=entry(items),
               sizes={k: dict(items=len(v), tenders=int(v["tender"].nunique()))
                      for k, v in dict(train=train, valid=valid, test=test).items()})
    print(json.dumps(res, indent=1), flush=True)

    fitted = model.fit(train, valid, bids)
    past = model.ProductHistory(train, bids)
    predictors = {"history": past.chance, "model": lambda i, p: model.chance(fitted, i, p)}

    x, y, own_y, own_p, news_y = [], [], [], [], []
    rng = np.random.default_rng(77)
    prices = []
    for d in range(DRAWS):
        own, r = model.rival(test, bids, 300 + d)
        price = test["market"].values * np.exp(rng.uniform(model.LOW, model.HIGH, len(test)))
        prices.append(price)
        y.append(model.wins(price, r, test["reference"].values))
        news_y.append(model.wins(price, test["best"].values, test["reference"].values))
        own_y.append(model.wins(own, r, test["reference"].values))
        own_p.append(own)
    big = pd.concat([test] * DRAWS, ignore_index=True)
    price, y = np.concatenate(prices), np.concatenate(y).astype(int)
    own_price, own_y = np.concatenate(own_p), np.concatenate(own_y).astype(int)
    res["chance"] = {k: score(y, f(big, price)) for k, f in predictors.items()}
    p = predictors["model"](big, price)
    res["reliability"] = reliability(y, p)
    res["reliability_newcomer"] = reliability(np.concatenate(news_y).astype(int), p)
    near = big["market"].values
    ok = (own_price > near / 4) & (own_price < near * 4)
    res["reliability_real_bids"] = reliability(own_y[ok], predictors["model"](big[ok], own_price[ok]))
    res["real_bids"] = {k: score(own_y[ok], f(big[ok], own_price[ok])) for k, f in predictors.items()}
    gain = fitted.feature_importance("gain")
    res["importance"] = dict(sorted(zip(model.FEATURES, (gain / gain.sum()).round(4).tolist()), key=lambda t: -t[1]))
    res["trees"] = fitted.best_iteration
    print(json.dumps({k: res[k] for k in ("chance", "real_bids", "reliability", "importance", "trees")}, indent=1), flush=True)

    res["money"], res["fifths"], res["tail"] = money(test, valid, bids, predictors)
    OUT.mkdir(exist_ok=True)
    fitted.save_model(OUT / "model.txt", num_iteration=fitted.best_iteration)
    (OUT / "study.json").write_text(json.dumps(res, indent=1), encoding="utf8")
    for r in res["money"]:
        print({k: (np.round(v, 4).tolist() if not isinstance(v, str) else v) for k, v in r.items()})
    print(res["fifths"], res["tail"])


if __name__ == "__main__":
    sys.exit(main())
