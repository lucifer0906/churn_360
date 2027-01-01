# Snapshot lineage and recovery

Run `python -m src.data.warehouse --input FILE.csv` from the repository root. Omit the argument for the demo source. Bootstrap calls this loader too. Snapshot IDs are SHA-256 over the original bytes with CRLF normalized to LF. Identical bytes yield a no-op on warehouse rows. Reordered records or a changed file create a new snapshot. These are versions of a source, never a monthly time series.

| Relation | Grain | Contract |
|---|---|---|
| snapshots | source digest | Load time, source name, row and churner counts |
| raw_customers | digest and customer ID | Unique validated rows, numeric charges, optional total bill |
| customers | same | Adds a binary outcome and fixed tenure band |
| segments | digest, contract and tenure band | Group totals, within-group churn, share of churn and billing |

The loader validates the entire file before publishing. A rejected snapshot leaves the existing tables intact. Inspect .runtime/snapshots/&lt;digest&gt;/quality.json and rejects.csv for row numbers and reasons. Correct the input and rerun. Each accepted directory contains a normalized source copy and a Parquet extract. The database transaction publishes a snapshot only after its aggregate counts reconcile. Use the snapshots table as the publication record. Keep raw identifiers local. For recovery, reingest the archived source into a fresh CHURN360_HOME.

The local demo renders the same two SQL models as dbt. Run dbt from the repository root in a separate environment with requirements-dbt.txt. Set CHURN360_DB to the absolute DuckDB path if using a custom home. Stop writers before running dbt. Use `dbt build --project-dir warehouse --profiles-dir warehouse`. The Airflow workflow serializes runs and invokes the loader before preprocessing. The model input excludes the identifier.
