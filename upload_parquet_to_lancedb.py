# This script expects a local Parquet file path, but the info in @file_context_0 suggests
# the data is coming from S3, and the script should download the Parquet file from S3 first.

import argparse

import sys
import os
import pyarrow.parquet as pq
import pandas as pd
import lancedb
import numpy as np
import boto3

def parse_args():
    parser = argparse.ArgumentParser(description="Upload a Parquet file from S3 to a LanceDB table.")
    parser.add_argument("--bucket", required=True, help="S3 bucket name containing the Parquet file")
    parser.add_argument("--key", required=True, help="S3 key (path) to the Parquet file")
    parser.add_argument("--lancedb-uri", default="s3://ansleysawsbucket/lancedb/mydb", help="Path/URI to the LanceDB database (default: s3://ansleysawsbucket/lancedb/mydb)")
    parser.add_argument("--table", default="embeddings_table", help="LanceDB table name (default: embeddings_table)")
    parser.add_argument("--mode", choices=["append", "overwrite"], default="append", help="Write mode (default: append)")
    parser.add_argument("--local-path", default=None, help="Optional: local path to save the downloaded Parquet file (default: use a temp file)")
    return parser.parse_args()

def download_parquet_from_s3(bucket, key, local_path):
    s3 = boto3.client("s3")
    try:
        s3.download_file(bucket, key, local_path)
        print(f"Downloaded s3://{bucket}/{key} to {local_path}")
    except Exception as e:
        print(f"Error downloading s3://{bucket}/{key}: {e}", file=sys.stderr)
        sys.exit(1)

def main():
    args = parse_args()
    bucket_name = args.bucket
    s3_key = args.key
    lancedb_uri = args.lancedb_uri
    table_name = args.table
    mode = args.mode

    # Determine local path for Parquet file
    if args.local_path:
        parquet_path = args.local_path
    else:
        import tempfile
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".parquet")
        parquet_path = tmp.name
        tmp.close()

    # Download Parquet file from S3
    print(f"Reading s3://{bucket_name}/{s3_key}")
    download_parquet_from_s3(bucket_name, s3_key, parquet_path)

    print(f"Reading local Parquet file: {parquet_path}")
    table = pq.read_table(parquet_path)
    df = table.to_pandas()

    # Normalize DataFrame types to avoid Arrow/LanceDB overflow issues
    # - embeddings to float32 lists
    # - large ints (e.g., simhash) to strings
    if "embedding" in df.columns:
        def _to_f32_list(v):
            if v is None:
                return None
            try:
                return np.asarray(v, dtype="float32").tolist()
            except Exception:
                return v
        df["embedding"] = df["embedding"].map(_to_f32_list)

    if "simhash" in df.columns:
        df["simhash"] = df["simhash"].astype(object).map(lambda x: str(x) if x is not None else None)

    for col in ["chunk_id", "doc_id", "run_id", "source_key", "sha256"]:
        if col in df.columns:
            df[col] = df[col].astype(str)

    print(f"Loaded {len(df)} rows. Writing to LanceDB table '{table_name}' with mode '{mode}'.")

    # Set LanceDB credentials to defaults if not present, to avoid error
    if "LANCEDB_URI" not in os.environ:
        os.environ["LANCEDB_URI"] = lancedb_uri
    if "LANCEDB_API_KEY" not in os.environ:
        # Set a dummy API key if not present; adjust as needed for your deployment
        os.environ["LANCEDB_API_KEY"] = "dummy-api-key"

    print(f"Connecting to LanceDB at '{lancedb_uri}'")
    db = lancedb.connect(lancedb_uri)
    if table_name in db.table_names():
        if mode == "overwrite":
            print(f"Overwriting table '{table_name}'")
            db.drop_table(table_name)
            db.create_table(table_name, data=df.to_dict(orient="records"), mode="overwrite")
        else:
            print(f"Appending to table '{table_name}'")
            tbl = db.open_table(table_name)
            tbl.add(df.to_dict(orient="records"))
    else:
        print(f"Creating table '{table_name}'")
        db.create_table(table_name, data=df.to_dict(orient="records"), mode="create")

    print("Done.")

if __name__ == "__main__":
    main()
