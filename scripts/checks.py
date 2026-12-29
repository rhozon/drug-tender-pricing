"""Checks on the main results, from the saved model: no cap on large sales, a simple way of choosing items,
the rule of the tender in the data, and why items were left out. Writes results/checks.json."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from tenderprice import data, decide, model
from study import COSTS, DRAWS, LAST, OUT, quotes_grid, rule_market, rule_reference, sale_value, splits


def ranking(items, bids):
    won = items[(items["status"] == "Homologado") & (items["best"] > 0)].set_index("item")
    first = bids[(bids["rank"] == 1) & (bids["price"] > 0)].drop_duplicates("item").set_index("item")["price"]
    x = won.join(first.rename("first"), how="inner")
    y = won[won["won_at"] > 0]
    return dict(first_is_cheapest=float((x["first"] <= x["best"] * 1.0001).mean()),
                result_is_cheapest=float(np.isclose(y["won_at"], y["best"], rtol=1e-4).mean()))


def left_out(items):
    winner = (items["status"] == "Homologado") & (items["best"] > 0)
    market = items["market"] > 0
    kept = items.index.isin(model.usable(items).index)
    return dict(no_winner=int((~winner).sum()), no_typical_price=int((winner & ~market).sum()),
                failed_checks=int((winner & market & ~kept).sum()), kept=int(kept.sum()))


def main():
    items = pd.read_parquet(data.DATA / "items_table.parquet")
    bids = pd.read_parquet(data.DATA / "bids_table.parquet")
    items = items[items["published"] < LAST].reset_index(drop=True)
    train, valid, test = splits(model.usable(items))
    res = dict(ranking=ranking(items, bids), left_out=left_out(items))

    fitted = lgb.Booster(model_file=str(OUT / "model.txt"))
    past = model.ProductHistory(train, bids)
    grids = {"history": quotes_grid(test, past.chance),
             "model": quotes_grid(test, lambda i, q: model.chance(fitted, i, q))}
    m, ref = test["market"].values, (test["reference"] / test["market"]).values
    rivals = [model.rival(test, bids, 900 + d)[1] / m for d in range(DRAWS)]
    full, held = (test["market"] * test["quantity"]).values, sale_value(test)
    top = full > np.quantile(full, 0.99)
    res["large_sales"] = dict(items=int(top.sum()), tenders=int(test["tender"][top].nunique()),
                              share_of_value=float(full[top].sum() / full.sum()))
    constants = {(r["cost"], r["measure"]): r for r in json.loads((OUT / "study.json").read_text())["money"]
                 if r["rule"] == "constants"}

    def earned(q, cost):
        q = np.where(q > cost, q, np.nan)
        played = [decide.replay(q, cost, r, ref) for r in rivals]
        return np.mean([p[0] for p in played], 0), np.mean([p[1] for p in played], 0)

    out, groups = [], []
    for cost in COSTS:
        c = constants[cost, "real"]
        quotes = {"market": rule_market(test, 1.0), "tuned_market": rule_market(test, c["tuned_market"]),
                  "tuned_reference": rule_reference(test, c["tuned_share"], c["tuned_sealed"]),
                  **{k: decide.best_quote(p, cost, g) for k, (g, p) in grids.items()}}
        margin = {}
        for k, q in quotes.items():
            margin[k], won = earned(q, cost)
            out.append(dict(cost=cost, rule=k, margin=decide.interval(margin[k], test["tender"], full),
                            win_rate=float(np.average(won, weights=full))))
        best = np.mean([np.maximum(np.minimum(r * 0.9999, ref) - cost, 0) for r in rivals], 0)
        out.append(dict(cost=cost, rule="perfect_knowledge", margin=decide.interval(best, test["tender"], full)))
        for k in ("tuned_reference", "history"):
            out.append(dict(cost=cost, rule=f"model_minus_{k}",
                            margin=decide.interval(margin["model"] - margin[k], test["tender"], full)))
    res["no_cap"] = out

    # Choosing items: the model's expected margin against sorting by reference over typical price.
    cost = 0.75
    grid, p = grids["model"]
    orders = {"model": (((grid - cost) * p).max(1), {}), "reference": (np.where(test["sealed"], 1.0, ref), {})}
    for measure, w in dict(item=np.ones(len(test)), real=held).items():
        c = constants[cost, measure]
        for k, (order, _) in orders.items():
            q = decide.best_quote(p, cost, grid) if k == "model" else rule_reference(test, c["tuned_share"], c["tuned_sealed"])
            got = earned(q, cost)[0]
            fifth = pd.qcut(pd.Series(order).rank(method="first"), 5, labels=False).values
            groups.append(dict(measure=measure, order=k,
                               earned=[float(np.average(got[fifth == j], weights=w[fifth == j])) for j in range(5)]))
    res["choosing_items"] = groups
    (OUT / "checks.json").write_text(json.dumps(res, indent=1), encoding="utf8")
    print(json.dumps({k: v for k, v in res.items() if k != "no_cap"}))
    for r in out:
        print(r["cost"], r["rule"], np.round(100 * np.array(r["margin"]), 2).tolist(), round(r.get("win_rate", 0), 3))


if __name__ == "__main__":
    main()
