"""Content-addressed ingestion. Only complete, valid snapshots become visible."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import duckdb
import pandas as pd
from src.config import PROJECT_ROOT, STATE
from src.data.load_and_clean import find_telco_csv
from src.data.validate_data import validate
from src.data.schema import FEATURE_COLUMNS


def build_views(db):
    # Use the same two SELECT statements for local bootstrap and dbt.
    for name in ("customers", "segments"):
        query = (PROJECT_ROOT / "warehouse/models" / f"{name}.sql").read_text(encoding="utf8")
        query = query.replace(
            "{{ source('ingestion', 'raw_customers') }}", "raw_customers"
        ).replace("{{ ref('customers') }}", "customers")
        db.execute(f"create or replace view {name} as {query}")


def ingest(path, root=STATE):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    key = hashlib.sha256(raw).hexdigest()
    folder = root / "snapshots" / key
    folder.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(BytesIO(raw), dtype={"customerID": str})
    report = validate(frame)
    (folder / "quality.json").write_text(json.dumps(report, indent=2))
    if not report["passed"]:
        rejects = pd.DataFrame(
            [{"source_row": i + 2, "reason": reason} for i, reason in report["errors"].items()],
            columns=["source_row", "reason"],
        )
        rejects.to_csv(folder / "rejects.csv", index=False)
        raise ValueError(f"Snapshot quarantined. See {folder}/quality.json")
    with duckdb.connect(str(root / "customers.duckdb")) as db:
        db.execute("""create table if not exists snapshots (
            snapshot_id varchar primary key, source_file varchar,
            customer_count bigint, churners bigint, loaded_at timestamp default current_timestamp)""")
        exists = db.execute("select 1 from snapshots where snapshot_id=?", [key]).fetchone()
        if not exists or not (folder / "customers.parquet").is_file():
            stage = frame.copy()
            stage["TotalCharges"] = pd.to_numeric(stage.TotalCharges, errors="coerce")
            for column in FEATURE_COLUMNS:
                if column not in ("TotalCharges", "MonthlyCharges", "SeniorCitizen", "tenure"):
                    stage[column] = stage[column].str.strip()
            stage.insert(0, "snapshot_id", key)
            stage.to_parquet(folder / "customers.parquet", index=False)
            (folder / "source.csv").write_bytes(raw)
        db.execute("begin")
        if not exists:
            db.register("stage_input", stage)
            db.execute(
                "create table if not exists raw_customers as select * from stage_input limit 0"
            )
            db.execute(
                "create unique index if not exists customer_key on raw_customers(snapshot_id,customerID)"
            )
            db.execute("insert into raw_customers by name select * from stage_input")
            db.execute(
                "insert into snapshots values (?,?,?,?,default)",
                [key, path.name, len(frame), int(frame.Churn.eq("Yes").sum())],
            )
        build_views(db)
        totals = db.execute(
            "select sum(customers),sum(churners) from segments where snapshot_id=?", [key]
        ).fetchone()
        if totals != (len(frame), int(frame.Churn.eq("Yes").sum())):
            raise ValueError("Warehouse reconciliation failed")
        db.execute("commit")
    return {
        "snapshot_id": key,
        "rows": len(frame),
        "inserted": 0 if exists else len(frame),
        "churners": int(totals[1]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()
    print(json.dumps(ingest(args.input or find_telco_csv())))
