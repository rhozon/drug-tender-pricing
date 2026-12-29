# Drug tender pricing

What price should a supplier quote in a public tender for medicines, and which items are worth entering?

Uses the open files of [Compras.gov.br](https://repositorio.dados.gov.br/seges/comprasgov/), Brazil's federal
purchasing system: 428,762 medicine items published from January 2024 to March 2026 and 2.1 million accepted
bids, losing ones included.

Write-up and interactive app:
[English](https://rhozon.github.io/portfolio/drug-tender-pricing.html) ·
[Português](https://rhozon.github.io/pt/portfolio/drug-tender-pricing.html)

## Main results

Test items published from January to March 2026, unseen by the model. Margin per 100 tendered at the
typical price (a lost item counts as zero; the top 1% of items by value weigh as much as the smallest of them),
for three cost scenarios (cost as a share of the typical price):

| Rule | Cost 60% | Cost 75% | Cost 90% |
|---|---|---|---|
| Repeat the typical price | 12.1 | 7.5 | 2.9 |
| Fixed multiple of the typical price | 14.3 | 8.2 | 3.7 |
| Product's own history | 14.4 | 8.2 | 4.6 |
| Fixed share of the reference value | 14.5 | 9.4 | 4.7 |
| Model | 16.7 | 9.0 | 4.2 |
| Knowing the rivals' bids | 30.6 | 18.6 | 9.8 |

- The model clearly beats the tuned share of the reference value only at a 60% cost, by value (+2.2, 95% interval
  1.3 to 3.2; +2.1 without the cap). At 75% and 90% the simple rule ties, or wins when the cap is removed
  (`results/checks.json`). Counting every item the same, there is no clear difference.
- Items whose reference value is below 0.7 of the typical price end without a winner 51% of the time,
  against 10% when it is above 2.5.
- On real bids the model overstates high chances: it says 95% and 69% happens.

## Method

1. **Typical price**: median winning price of the same catalogue code and unit over the previous 365 days, at
   least ten results, all decided before the item was published (`tenderprice/data.py`).
2. **Chance of winning**: LightGBM classifier that can only fall as the price rises, trained on prices drawn at
   random and labelled by the rule of the tender (`tenderprice/model.py`).
3. **Quote**: the price with the highest margin times chance (`tenderprice/decide.py`).
4. **Replay**: every rule takes the place of a random bidder in the test tenders; intervals redraw whole tenders.

## Run it

Python 3.12+, Node 18+ and about 2 GB free.

```bash
pip install -e ".[dev]"
export TENDER_DATA=/path/to/data
python scripts/fetch.py
python scripts/build.py
python scripts/study.py
python scripts/seeds.py 11
python scripts/checks.py
python scripts/export_app.py
pytest -v
```

The tests need no download. To open the app: `python -m http.server -d app`.

## Limits

Rivals do not react to your price, supplier costs are scenarios, and bids are published only for items that had a
winner. The official files lack the catalogue code for items published from late April to September 2026, so the
study stops in March. The counts by value were added after seeing the per-item count on the same test period;
all are in `results/`. A high price on one item is not evidence of wrongdoing.

## Data and licence

Source: Ministry of Management and Innovation in Public Services, Brazil, open data of Compras.gov.br. Raw files are
not redistributed here; `app/data.json` holds only aggregates by product. Code under the MIT licence.
