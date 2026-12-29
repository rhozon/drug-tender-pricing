"""Fetch the official monthly files and keep only medicines (material class 6505).

Usage: python scripts/fetch.py [2024-01 2026-12]
Files go to TENDER_DATA (default ./data). The zipped originals are deleted once filtered.
"""
import os
import shutil
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb

BASE = "https://repositorio.dados.gov.br/seges/comprasgov/"
DATA = Path(os.environ.get("TENDER_DATA", "data"))
MEDICINES = "6505"
BID_COLUMNS = ["id", "id_compra_item", "identificacao_participante", "porte_empresa_participante", "uf",
               "quantidade_solicitada", "valor_proposta_calculado", "valor_lance_calculado",
               "valor_negociado_julgamento_calculado", "situacao_proposta", "classificacao",
               "data_hora_inclusao"]


def months(first, last):
    y, m = map(int, first.split("-"))
    while f"{y}-{m:02d}" <= last:
        yield y, m
        y, m = (y, m + 1) if m < 12 else (y + 1, 1)


def grab(url, folder):
    """Download one zip and return the path of the CSV inside it."""
    target = folder / url.rsplit("/", 1)[1]
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=120) as r, open(target, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            with zipfile.ZipFile(target) as z:
                names = z.namelist()
                if len(names) != 1 or Path(names[0]).name != names[0]:
                    raise ValueError(f"unexpected content in {url}: {names}")
                z.extractall(folder)
            target.unlink()
            return folder / names[0]
        except (OSError, zipfile.BadZipFile):
            if attempt == 3:
                raise
    raise RuntimeError(url)


def csv(path):
    return (f"read_csv('{path.as_posix()}', delim=';', header=true, quote='\"', escape='\"', "
            "all_varchar=true, max_line_size=20000000)")


def month(ym):
    y, m = ym
    tag = f"{y}-{m:02d}"
    done = {k: DATA / k / f"{tag}.parquet" for k in ("items", "tenders", "bids")}
    if all(p.exists() for p in done.values()):
        return tag, "kept"
    tmp = DATA / "tmp" / tag
    tmp.mkdir(parents=True, exist_ok=True)
    for p in done.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    pncp = f"{BASE}pncp/{y}/{m:02d}/"
    db = duckdb.connect()
    db.execute("set threads=2; set memory_limit='3GB'")
    items = csv(grab(f"{pncp}compra_item_{y}_{m:02d}.csv.zip", tmp))
    db.execute(f"create table items as select * from {items} where codigo_classe='{MEDICINES}'")
    db.execute(f"copy items to '{done['items'].as_posix()}' (format parquet)")
    tenders = csv(grab(f"{pncp}compra_{y}_{m:02d}.csv.zip", tmp))
    db.execute(f"copy (select * from {tenders} where id_compra in (select id_compra from items)) "
               f"to '{done['tenders'].as_posix()}' (format parquet)")
    bids = csv(grab(f"{BASE}propostas/{y}/{m:02d}/propostas-{tag}.csv.zip", tmp))
    # Proposal files are split by another date and carry no material class, so every row is kept
    # here, without names or free text, and matched to its item later, across months.
    db.execute(f"copy (select {', '.join(BID_COLUMNS)} from {bids}) "
               f"to '{done['bids'].as_posix()}' (format parquet, compression zstd)")
    n = [db.execute(f"select count(*) from '{p.as_posix()}'").fetchone()[0] for p in done.values()]
    db.close()
    shutil.rmtree(tmp)
    return tag, n


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        for tag, n in pool.map(month, list(months(*(sys.argv[1:3] or ("2024-01", "2026-12"))))):
            print(tag, n, flush=True)
