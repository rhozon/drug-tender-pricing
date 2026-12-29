"""The page's JavaScript against the Python package."""
import json
import shutil
import subprocess
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from tenderprice import decide, model

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")


def node(expression, data=None):
    code = (f"const C=require({json.dumps(str(ROOT / 'app/core.js'))});"
            f"const A=JSON.parse(require('fs').readFileSync({json.dumps(str(ROOT / 'app/data.json'))},'utf8'));"
            "const d=JSON.parse(require('fs').readFileSync(0,'utf8'));"
            f"console.log(JSON.stringify({expression}))")
    done = subprocess.run(["node", "-e", code], input=json.dumps(data), capture_output=True, text=True,
                          encoding="utf-8", check=True)
    return json.loads(done.stdout)


def cases(n, seed=0):
    rng = np.random.default_rng(seed)
    market = 10 ** rng.uniform(-2, 3, n)
    sealed = rng.random(n) < 0.3
    return pd.DataFrame(dict(
        market=market, sealed=sealed, reference=market * np.exp(rng.uniform(-1, 1.5, n)),
        quantity=np.round(10 ** rng.uniform(0, 6, n)), spread=rng.uniform(0, 1, n),
        past_wins=rng.integers(10, 400, n), usual_bidders=rng.integers(1, 20, n).astype(float),
        drift=rng.normal(0, 0.2, n), usual_cut=-rng.uniform(0, 1, n), small_only=rng.random(n) < 0.4,
        framework=rng.random(n) < 0.6, auction=rng.random(n) < 0.9, sphere=rng.choice(list("FEM"), n),
        region=rng.choice(model.REGIONS, n)))


def as_js(x):
    rows = json.loads(x.to_json(orient="records"))
    for r in rows:
        if r["sealed"]:
            r["reference"] = None
    return rows


def test_same_chance_as_python():
    fitted = lgb.Booster(model_file=str(ROOT / "results/model.txt"))
    x = cases(400)
    price = x["market"].values * np.exp(np.random.default_rng(1).uniform(model.LOW, model.HIGH, len(x)))
    theirs = node("d.c.map((c,i)=>C.chance(A.trees,c,d.p[i]))", dict(c=as_js(x), p=price.tolist()))
    assert np.allclose(theirs, model.chance(fitted, x, price), atol=2e-3)


def test_same_suggested_quote():
    fitted = lgb.Booster(model_file=str(ROOT / "results/model.txt"))
    x = cases(40, 5).assign(sealed=True)
    grid = np.outer(x["market"], decide.GRID)
    p = np.array([model.chance(fitted, x.iloc[[i] * len(decide.GRID)], grid[i]) for i in range(len(x))])
    ours = decide.best_quote(p, 0.75) * x["market"].values
    theirs = node("d.map(c=>C.best(C.curve(A.trees,c),0.75*c.market).price)", as_js(x))
    assert (np.abs(np.log(np.array(theirs) / ours)) < 0.05).mean() > 0.95


def test_public_ceiling_and_hopeless_cost():
    c = as_js(cases(1).assign(sealed=False, reference=2.0, market=1.0))[0]
    assert node("C.chance(A.trees,d,2.01)", c) == 0
    assert node("C.best(C.curve(A.trees,d),2.5)", c) is None
    assert 2.0 in node("C.curve(A.trees,d).map(q=>q.price)", c)


@pytest.mark.parametrize("text,value", [("0,028", 0.028), ("0.028", 0.028), ("1.234,56", 1234.56),
                                        ("1,234.56", 1234.56), ("R$ 12", 12), ("7,5", 7.5)])
def test_number(text, value):
    assert node("C.number(d)", text) == value


@pytest.mark.parametrize("text,value", [("40000", 40000), ("1.000", 1000), ("10,000", 10000), ("1.000.000", 1000000)])
def test_quantity(text, value):
    assert node("C.whole(d)", text) == value


def test_bad_numbers_are_refused():
    assert node("[C.number('abc'),C.number(''),C.number('1.2.3'),C.number('-5')].map(x=>x!==x)") == [True] * 4
    assert node("['-5','0,5','1.00','x',''].map(C.whole).map(x=>x!==x)") == [True] * 5


def test_products_carry_no_supplier_or_buyer():
    app = json.loads((ROOT / "app/data.json").read_text(encoding="utf8"))
    assert all(len(p) == 10 for p in app["products"])
    assert set(app) == {"trees", "products", "study", "by_bidders"}
