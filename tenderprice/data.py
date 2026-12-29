"""Turn the official files into one row per item and one row per accepted bid."""
import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

DATA = Path(os.environ.get("TENDER_DATA", "data"))
REGION = {**dict.fromkeys("AC AM AP PA RO RR TO".split(), "N"),
          **dict.fromkeys("AL BA CE MA PB PE PI RN SE".split(), "NE"),
          **dict.fromkeys("DF GO MS MT".split(), "CO"),
          **dict.fromkeys("ES MG RJ SP".split(), "SE"),
          **dict.fromkeys("PR RS SC".split(), "S")}
FAILED = ("Deserto", "Fracassado")
WINDOW = 365  # days of past results that define the market price
MIN_WINS = 10

ITEMS = """
with one as (
  select id_compra_item from read_parquet('{d}/items/*.parquet') group by 1 having count(*) = 1)
select i.id_compra_item as item, i.id_compra as tender, i.cod_item_catalogo as code,
       trim(i.unidade_medida) as unit, i.descricao_resumida as name,
       i.descricao_detalhada as detail, i.situacao_compra_item_nome as status,
       try_cast(i.valor_unitario_estimado as double) as reference,
       i.orcamento_sigiloso = 'True' as sealed,
       try_cast(i.quantidade as double) as quantity,
       i.tipo_beneficio_nome like 'Participação exclusiva%' as small_only,
       try_cast(t.data_publicacao_pncp as timestamp) as published,
       try_cast(t.data_encerramento_proposta_pncp as timestamp) as closes,
       try_cast(i.data_resultado as timestamp) as decided,
       try_cast(i.valor_unitario_resultado as double) as won_at,
       t.unidade_orgao_uf_sigla as state, t.orgao_entidade_esfera_id as sphere,
       t.srp = 'True' as framework, t.modo_disputa_nome_pncp as mode,
       t.modalidade_nome like 'Preg%' as auction
from read_parquet('{d}/items/*.parquet') i
join one using (id_compra_item)
join (select * from read_parquet('{d}/tenders/*.parquet')
      qualify row_number() over (partition by id_compra order by data_atualizacao_pncp desc) = 1) t
  on t.id_compra = i.id_compra
where i.criterio_julgamento_nome = 'Menor preço' and t.contratacao_excluida = 'False'
  and t.modo_disputa_nome_pncp <> 'Não se aplica'
order by item
"""

# A final price is the negotiated value, else the last bid, else the first proposal (official note).
BIDS = """
select id_compra_item as item,
       coalesce(nullif(try_cast(valor_negociado_julgamento_calculado as double), 0),
                nullif(try_cast(valor_lance_calculado as double), 0),
                try_cast(valor_proposta_calculado as double)) as price,
       try_cast(valor_proposta_calculado as double) as first_price,
       try_cast(classificacao as int) as rank
from read_parquet('{d}/bids/*.parquet')
where id_compra_item in (select item from items)
qualify row_number() over (partition by id_compra_item, identificacao_participante
                           order by data_hora_inclusao desc, id desc) = 1
order by item, price, first_price, rank
"""


def load(folder=DATA):
    db = duckdb.connect()
    db.execute("set threads=6; set memory_limit='6GB'")
    items = db.execute(ITEMS.format(d=Path(folder).as_posix())).df()
    db.register("items", items)
    bids = db.execute(BIDS.format(d=Path(folder).as_posix())).df()
    items["region"] = items["state"].map(REGION)
    return items, bids


def summarise(bids):
    """Per item: accepted bidders, best and second best accepted price, cheaper bids turned down."""
    ok = bids[bids["rank"].notna() & (bids["price"] > 0)].sort_values(["item", "price"], kind="stable")
    place = ok.groupby("item").cumcount()
    out = pd.DataFrame({"bidders": ok.groupby("item").size()})
    out["best"] = ok[place == 0].set_index("item")["price"]
    out["second"] = ok[place == 1].set_index("item")["price"]
    out["first_offer"] = ok[ok["first_price"] > 0].groupby("item")["first_price"].min()
    refused = bids[bids["rank"].isna() & (bids["price"] > 0)]
    cheaper = refused[refused["price"].values < refused["item"].map(out["best"]).values]
    out["cheaper_refused"] = cheaper.groupby("item").size()
    out["cheaper_refused"] = out["cheaper_refused"].fillna(0)
    return out


def history(items):
    """What was already known about the same product and unit on the day the item was published.

    Uses only results decided strictly before that day, at most WINDOW days old.
    """
    out = np.full((len(items), 6), np.nan)
    pub = items["published"].values.astype("datetime64[D]")
    dec = items["decided"].values.astype("datetime64[D]")
    won = items["won_at"].values
    good = (items["status"].values == "Homologado") & (won > 0) & ~np.isnat(dec)
    bidders = items["bidders"].values
    ref = np.where(items["sealed"].values, np.nan, items["reference"].values)
    for rows in items.groupby(["code", "unit"], sort=False).indices.values():
        past = rows[good[rows]]
        past = past[np.argsort(dec[past], kind="stable")]
        when = dec[past]
        logs = np.log(won[past])
        cut = logs - np.log(np.where(ref[past] > 0, ref[past], np.nan))
        lo = np.searchsorted(when, pub[rows] - np.timedelta64(WINDOW, "D"), "left")
        hi = np.searchsorted(when, pub[rows], "left")
        for r, a, b in zip(rows, lo, hi):
            if b - a < MIN_WINS:
                continue
            w = logs[a:b]
            q1, q2, q3 = np.percentile(w, (25, 50, 75))
            c = cut[a:b][np.isfinite(cut[a:b])]
            n = bidders[past[a:b]]
            n = n[np.isfinite(n)]
            out[r] = (np.exp(q2), q3 - q1, b - a, np.median(n) if len(n) else np.nan,
                      np.median(logs[max(a, b - 10):b]) - q2, np.median(c) if len(c) else np.nan)
    cols = ["market", "spread", "past_wins", "usual_bidders", "drift", "usual_cut"]
    return items.assign(**dict(zip(cols, out.T)))


def table(folder=DATA):
    """Items with their history and bid summary, plus the accepted bids."""
    items, bids = load(folder)
    items = items.merge(summarise(bids), left_on="item", right_index=True, how="left")
    items = history(items)
    return items, bids[bids["rank"].notna() & (bids["price"] > 0)].reset_index(drop=True)
