"""From chance to price: which quote earns most on average, given what the product costs you."""
import numpy as np

GRID = np.exp(np.linspace(np.log(0.25), np.log(4.0), 81))  # quotes, relative to the market price


def best_quote(chances, cost, grid=GRID):
    """`chances` is items x grid; `cost` is relative to the market price. `grid` may differ by item.

    Returns the quote (relative) with the highest expected margin, or NaN when none beats the cost.
    """
    cost = np.broadcast_to(np.asarray(cost, float), (len(chances),))
    grid = np.broadcast_to(grid, chances.shape)
    gain = (grid - cost[:, None]) * chances
    pick = np.arange(len(gain)), gain.argmax(1)
    return np.where(gain[pick] > 0, grid[pick], np.nan)


def replay(quote, cost, rival_best, ceiling):
    """Margin actually earned, in units of the market price. No quote means no margin."""
    q = np.where(np.isfinite(quote), quote, np.inf)
    won = (q < rival_best) & (q <= ceiling)
    return np.where(won, np.where(won, q, 0) - cost, 0.0), won


def interval(values, groups, weights=None, draws=400, seed=1):
    """Weighted mean and 95% interval, redrawing whole tenders."""
    weights = np.ones(len(values)) if weights is None else np.asarray(weights, float)
    _, g = np.unique(groups, return_inverse=True)
    s, n = np.bincount(g, values * weights), np.bincount(g, weights)
    w = np.random.default_rng(seed).multinomial(len(n), np.full(len(n), 1 / len(n)), draws)
    m = (w @ s) / (w @ n)
    return [float(s.sum() / n.sum()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]
