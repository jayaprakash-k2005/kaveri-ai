"""Clean the supplied CSV pack and build the relational SQLite database."""
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from sqlalchemy import (Boolean, Column, Float, ForeignKey, Integer, MetaData,
                        String, Table, create_engine, inspect, text)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATABASE = ROOT / "kaveri.db"
metadata = MetaData()

regions = Table("regions", metadata,
    Column("region_id", String, primary_key=True), Column("region_name", String, nullable=False),
    Column("sales_head", String, nullable=False), Column("target_2024", Float, nullable=False))
customers = Table("customers", metadata,
    Column("customer_id", String, primary_key=True), Column("company_name", String, nullable=False),
    Column("country", String, nullable=False), Column("city", String, nullable=False),
    Column("region_id", String, ForeignKey("regions.region_id"), nullable=False),
    Column("segment", String, nullable=False), Column("joined_on", String, nullable=False))
products = Table("products", metadata,
    Column("product_id", String, primary_key=True), Column("product_name", String, nullable=False),
    Column("category", String, nullable=False), Column("list_price", Float, nullable=False))
orders = Table("orders", metadata,
    Column("order_id", String, primary_key=True),
    Column("customer_id", String, ForeignKey("customers.customer_id"), nullable=False),
    Column("order_date", String, nullable=False), Column("status", String, nullable=False),
    Column("sales_channel", String, nullable=False), Column("total_amount", Float, nullable=False))
order_items = Table("order_items", metadata,
    Column("order_item_id", Integer, primary_key=True),
    Column("order_id", String, ForeignKey("orders.order_id"), nullable=False),
    Column("product_id", String, ForeignKey("products.product_id"), nullable=False),
    Column("quantity", Integer, nullable=False), Column("unit_price", Float, nullable=False),
    Column("line_total", Float, nullable=False))


def clean_date(value: str) -> str:
    value = value.strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(value, fmt).date().isoformat()
        except ValueError:
            pass
    raise ValueError(f"Unsupported date value: {value!r}")


def read_rows(filename: str) -> list[dict]:
    with (DATA / filename).open(newline="", encoding="utf-8-sig") as handle:
        rows = []
        seen = set()
        for raw in csv.DictReader(handle):
            row = {key.strip(): value.strip() for key, value in raw.items()}
            if "order_date" in row:
                row["order_date"] = clean_date(row["order_date"])
            if "joined_on" in row:
                row["joined_on"] = clean_date(row["joined_on"])
            marker = tuple(row.items())
            if marker in seen:
                continue
            seen.add(marker)
            rows.append(row)
        return rows


def typed(table: Table, rows: list[dict]) -> list[dict]:
    result = []
    for row in rows:
        converted = {}
        for column in table.columns:
            value = row[column.name]
            if isinstance(column.type, Integer):
                value = int(value)
            elif isinstance(column.type, (Float,)):
                value = float(value)
            converted[column.name] = value
        result.append(converted)
    return result


def main() -> None:
    if not all((DATA / name).is_file() for name in
               ("regions.csv", "customers.csv", "products.csv", "orders.csv", "order_items.csv")):
        raise FileNotFoundError("Expected all five source CSV files in data/")
    engine = create_engine(f"sqlite:///{DATABASE.as_posix()}")
    with engine.begin() as connection:
        connection.execute(text("PRAGMA foreign_keys=ON"))
        metadata.drop_all(connection)
        metadata.create_all(connection)
        for table, filename in ((regions, "regions.csv"), (customers, "customers.csv"),
                                 (products, "products.csv"), (orders, "orders.csv"),
                                 (order_items, "order_items.csv")):
            connection.execute(table.insert(), typed(table, read_rows(filename)))
        counts = {name: connection.execute(text(f"SELECT COUNT(*) FROM {name}")).scalar_one()
                  for name in inspect(connection).get_table_names()}
        invalid_fk = connection.execute(text("PRAGMA foreign_key_check")).all()
    if counts.get("customers") != 128:
        raise ValueError(f"Expected exactly 128 cleaned customers; found {counts.get('customers')}")
    if invalid_fk:
        raise ValueError(f"Foreign key violations found: {invalid_fk[:5]}")
    print(f"Created {DATABASE} with cleaned row counts: {counts}")


if __name__ == "__main__":
    main()
