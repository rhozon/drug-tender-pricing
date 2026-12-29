"""Build the item and bid tables from the filtered official files (a few minutes, once)."""
from tenderprice import data

if __name__ == "__main__":
    items, bids = data.table()
    items.to_parquet(data.DATA / "items_table.parquet")
    bids.to_parquet(data.DATA / "bids_table.parquet")
    print(len(items), "items", len(bids), "accepted bids")
