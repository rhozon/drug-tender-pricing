"""Write app/data.json: the fitted trees, the products and the study's numbers."""
import json
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from tenderprice import data, model

ROOT = Path(__file__).resolve().parents[1]
LAST = pd.Timestamp("2026-04-01")
PRODUCTS = 400


def flat(tree):
    out = dict(f=[], t=[], d=[], l=[], r=[], v=[])

    def walk(node):
        if "leaf_value" in node and "split_feature" not in node:
            out["v"].append(float(f"{node['leaf_value']:.5g}"))
            return -len(out["v"])
        i = len(out["f"])
        out["f"].append(node["split_feature"])
        out["t"].append(float(f"{node['threshold']:.7g}"))
        out["d"].append(int(node["default_left"]) if node["missing_type"] == "NaN" else -1)
        out["l"].append(0)
        out["r"].append(0)
        out["l"][i] = walk(node["left_child"])
        out["r"][i] = walk(node["right_child"])
        return i

    walk(tree["tree_structure"])
    return out


def label(text):
    """'CAPTOPRIL, CONCENTRAÇÃO: 25 MG' becomes 'Captopril, 25 mg'."""
    text = re.sub(r"\b(concentração|dosagem|forma ?farmac[êe]utica|composição|apresentação)\s*:?\s*", "",
                  str(text).lower())
    text = re.sub(r"\s+", " ", text).strip(" ,.;")
    text = re.sub(r"\bui\b", "UI", text)
    return (text[:1].upper() + text[1:])[:90].rstrip(" ,.;")


def products(items):
    now = items.drop_duplicates(["code", "unit"], keep="last").assign(
        item="now", status="Em andamento", published=LAST, decided=pd.NaT)
    x = data.history(pd.concat([items, now], ignore_index=True)).iloc[len(items):]
    x = x[(x["market"] > 0) & (x["spread"] < 1)].nlargest(PRODUCTS, "past_wins")
    year = items[items["published"] >= LAST - pd.Timedelta(days=365)]
    g = year.groupby(["code", "unit"])
    texts = g["detail"].agg(lambda s: s.value_counts().index[0])
    quantity = g["quantity"].median()
    ratio = year[~year["sealed"]].groupby(["code", "unit"])["reference"].median()
    rows = []
    for r in x.itertuples():
        k = (r.code, r.unit)
        rows.append([label(texts[k]), r.unit, float(f"{r.market:.4g}"), round(r.spread, 3), int(r.past_wins),
                     float(r.usual_bidders), round(r.drift, 3), round(r.usual_cut, 3),
                     int(quantity[k]), float(f"{ratio.get(k, np.nan):.4g}")])
    return sorted((r for r in rows if r[-1] == r[-1]), key=lambda r: (r[0], r[1]))


def main():
    study = json.loads((ROOT / "results/study.json").read_text(encoding="utf8"))
    fitted = lgb.Booster(model_file=str(ROOT / "results/model.txt"))
    assert fitted.feature_name() == model.FEATURES
    items = pd.read_parquet(data.DATA / "items_table.parquet")
    items = items[items["published"] < LAST].reset_index(drop=True)
    out = dict(trees=[flat(t) for t in fitted.dump_model()["tree_info"]], products=products(items),
               study={k: study[k] for k in ("entry", "money", "fifths", "reliability", "reliability_real_bids")},
               by_bidders=study["describe"]["by_bidders"])
    path = ROOT / "app/data.json"
    path.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf8")
    print(len(out["trees"]), "trees", len(out["products"]), "products", path.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
