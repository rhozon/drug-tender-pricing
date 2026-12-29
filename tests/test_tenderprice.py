import numpy as np
import pandas as pd

from tenderprice import data, decide, model


def bids(rows):
    return pd.DataFrame(rows, columns=["item", "price", "first_price", "rank"])


def items(n, **over):
    d = pd.date_range("2025-01-01", periods=n)
    base = dict(item=[str(i) for i in range(n)], tender=[str(i) for i in range(n)], code="1", unit="u",
                status="Homologado", published=d, decided=d, won_at=np.arange(1.0, n + 1), bidders=3.0,
                sealed=False, reference=100.0, quantity=10.0, best=np.arange(1.0, n + 1), second=np.nan,
                small_only=False, framework=True, auction=True, sphere="F", region="S")
    return pd.DataFrame({**base, **over})


def test_summary_keeps_only_accepted_bids_and_counts_cheaper_refusals():
    s = data.summarise(bids([("a", 5, 9, 2), ("a", 4, 8, 1), ("a", 3, 3, np.nan), ("a", 7, 7, np.nan),
                             ("b", 2, 2, 1)]))
    cols = ["bidders", "best", "second", "first_offer", "cheaper_refused"]
    assert s.loc["a", cols].tolist() == [2, 4, 5, 8, 1]
    assert s.loc["b", "bidders"] == 1 and np.isnan(s.loc["b", "second"])


def test_market_price_never_uses_results_of_the_same_day_or_later():
    h = data.history(items(12))
    assert np.isnan(h["market"][9])  # nine earlier results only
    assert np.isclose(h["market"][10], np.exp(np.median(np.log(np.arange(1, 11)))))
    changed = items(12)
    changed.loc[10:, "won_at"] = 1e6  # its own and a later result must not matter
    assert data.history(changed)["market"][10] == h["market"][10]


def test_market_price_forgets_old_results_and_other_units():
    x = items(12)
    x.loc[11, "published"] = pd.Timestamp("2027-01-01")
    assert np.isnan(data.history(x)["market"][11])
    y = items(12)
    y.loc[:3, "unit"] = "box"
    assert data.history(y)["market"].isna().all()


def test_failed_items_do_not_enter_the_market_price():
    x = items(12)
    x.loc[0, "status"] = "Fracassado"
    assert np.isnan(data.history(x)["market"][10])


def test_rival_is_the_best_of_the_others():
    x = items(2, best=[4.0, 6.0], second=[5.0, np.nan])
    b = bids([("0", 4, 4, 1), ("0", 5, 5, 2), ("1", 6, 6, 1)])
    seen = {}
    for seed in range(20):
        own, r = model.rival(x, b, seed)
        seen[own[0]] = r[0]
        assert np.isinf(r[1])
    assert seen == {4: 5, 5: 4}


def test_rule_of_the_tender():
    w = model.wins(np.array([4, 5, 6, 9]), np.array([5, 5, np.inf, np.inf]), 8)
    assert w.tolist() == [True, False, True, False]


KNOWN = dict(market=10.0, spread=0.2, past_wins=30, usual_bidders=3, drift=0, usual_cut=-0.2)


def test_sealed_reference_is_hidden_from_the_model():
    m = model.matrix(items(2, sealed=[True, False], **KNOWN), np.array([10.0, 10.0]))
    assert np.isnan(m["ref_ratio"][0]) and np.isclose(m["ref_ratio"][1], np.log(10))


def test_chance_falls_with_price_and_is_zero_above_a_public_ceiling():
    rng = np.random.default_rng(0)
    n = 4000
    best = 10 * np.exp(rng.normal(0, 0.2, n))
    x = items(n, published=pd.Timestamp("2025-01-01"), decided=pd.Timestamp("2025-01-01"),
              **{**KNOWN, "reference": 15.0, "best": best, "second": best * 1.05})
    b = pd.concat([bids(list(zip(x["item"], x["best"], x["best"], [1] * n))),
                   bids(list(zip(x["item"], x["second"], x["second"], [2] * n)))])
    f = model.fit(x[:3000], x[3000:], b, rounds=60)
    one = x.iloc[[0] * len(decide.GRID)]
    p = model.chance(f, one, decide.GRID * 10)
    assert (np.diff(p) <= 1e-12).all() and p[0] > 0.9
    assert (p[decide.GRID * 10 > 15] == 0).all()


def test_best_quote_and_replay():
    grid = np.array([1.0, 2.0, 3.0])
    q = decide.best_quote(np.array([[0.9, 0.5, 0.1], [0.9, 0.5, 0.1]]), np.array([0.5, 5]), grid)
    assert q[0] == 2 and np.isnan(q[1])  # expected margins .45, .75, .25; then nothing above cost
    m, won = decide.replay(np.array([2, np.nan, 2, 2]), 0.5, np.array([3, 3, 1.5, 3]), np.array([9, 9, 9, 1]))
    assert m.tolist() == [1.5, 0, 0, 0] and won.tolist() == [True, False, False, False]


def test_interval_redraws_whole_tenders():
    v = np.r_[np.zeros(50), np.ones(50)]
    assert decide.interval(v, np.repeat([0, 1], 50)) == [0.5, 0.0, 1.0]


def test_interval_weights_items_by_value():
    assert decide.interval(np.array([0.0, 1.0]), [0, 1], [3, 1])[0] == 0.25
