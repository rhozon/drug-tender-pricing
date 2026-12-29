"""Refit the model with another random seed and compare it again with the tuned share of the reference value."""
import json
import sys

import numpy as np
import pandas as pd

from tenderprice import data, decide, model
from study import COSTS, DRAWS, LAST, OUT, quotes_grid, rule_reference, sale_value, splits


def main(seed):
    items = pd.read_parquet(data.DATA / "items_table.parquet")
    bids = pd.read_parquet(data.DATA / "bids_table.parquet")
    train, valid, test = splits(model.usable(items[items["published"] < LAST].reset_index(drop=True)))
    fitted = model.fit(train, valid, bids, seed=seed)
    grid, p = quotes_grid(test, lambda i, q: model.chance(fitted, i, q))
    m, ref = test["market"].values, (test["reference"] / test["market"]).values
    rivals = [model.rival(test, bids, 900 + d)[1] / m for d in range(DRAWS)]
    constants = {(r["cost"], r["measure"]): r for r in json.loads((OUT / "study.json").read_text())["money"]
                 if r["rule"] == "constants"}
    out = []
    for cost in COSTS:
        for measure, w in dict(item=np.ones(len(test)), real=sale_value(test)).items():
            c = constants[cost, measure]
            margins = []
            for q in (decide.best_quote(p, cost, grid), rule_reference(test, c["tuned_share"], c["tuned_sealed"])):
                q = np.where(q > cost, q, np.nan)
                margins.append(np.mean([decide.replay(q, cost, r, ref)[0] for r in rivals], 0))
            out.append(dict(seed=seed, cost=cost, measure=measure, model=decide.interval(margins[0], test["tender"], w)[0],
                            minus_reference=decide.interval(margins[0] - margins[1], test["tender"], w)))
    (OUT / f"seed_{seed}.json").write_text(json.dumps(out, indent=1), encoding="utf8")
    for r in out:
        print(r["seed"], r["cost"], r["measure"], round(r["model"], 4), np.round(r["minus_reference"], 4).tolist())


if __name__ == "__main__":
    main(int(sys.argv[1]))
