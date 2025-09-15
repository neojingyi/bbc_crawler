import argparse
import json
import sys
from typing import List, Optional
import os
from dotenv import load_dotenv, find_dotenv
import boto3
from botocore.exceptions import ClientError

load_dotenv(find_dotenv()) 

AWS_REGION = os.getenv("AWS_REGION", "eu-west-2")
S3_BUCKET = os.getenv("S3_BUCKET", "")


def list_s3_json_objects(prefix: str) -> List[str]:
    s3 = boto3.client("s3")
    paginator = s3.get_paginator("list_objects_v2")
    keys: List[str] = []
    try:
        for page in paginator.paginate(Bucket=S3_BUCKET, Prefix=prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if key.lower().endswith(".json") and not key.endswith("/"):
                    keys.append(key)
    except ClientError as e:
        print(f"Error listing objects: {e}", file=sys.stderr)
        sys.exit(1)
    return keys


def read_s3_json(key: str):
    s3 = boto3.client("s3")
    try:
        obj = s3.get_object(Bucket=S3_BUCKET, Key=key)
        body = obj["Body"].read()
        return json.loads(body)
    except ClientError as e:
        print(f"Error reading s3://{S3_BUCKET}/{key}: {e}", file=sys.stderr)
        return None
    except json.JSONDecodeError as e:
        print(f"Invalid JSON in s3://{S3_BUCKET}/{key}: {e}", file=sys.stderr)
        return None


def write_local_json(path: str, data) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


def upload_s3_json(key: str, data) -> None:
    s3 = boto3.client("s3")
    body = json.dumps(data, ensure_ascii=False).encode("utf-8")
    s3.put_object(Bucket=S3_BUCKET, Key=key, Body=body, ContentType="application/json; charset=utf-8")


def combine_json(prefix: str = "", mode: str = "list"):
    """
    Combine all JSON files in the S3 bucket (optionally under a prefix) into a single list or merged dict.

    The prefix is not strictly required, but is used to limit which S3 objects are included.
    If you remove the prefix, all JSON files in the bucket will be combined, which may be slow or undesired for large buckets.

    For most use cases, you want to specify a prefix to only combine a subset of files (e.g., a folder like 'bbc/news/').
    If you want to combine all JSON files in the bucket, you can pass an empty string as the prefix.

    This function is kept for backward compatibility and to allow explicit control over which files are combined.
    """
    keys = list_s3_json_objects(prefix)
    if not keys:
        print("No JSON files found.")
        return [] if mode == "list" else {}

    print(f"Found {len(keys)} JSON files under s3://{S3_BUCKET}/{prefix}")

    combined_list = []
    combined_dict = {}
    files_processed = 0

    for key in keys:
        payload = read_s3_json(key)
        if payload is None:
            continue
        files_processed += 1

        if mode == "list":
            if isinstance(payload, list):
                combined_list.extend(payload)
            else:
                # Wrap non-list JSON as a single item
                combined_list.append(payload)
        elif mode == "merge":
            if isinstance(payload, dict):
                # Shallow merge; later files override earlier ones on key conflict
                combined_dict.update(payload)
            else:
                print(
                    f"Skipping non-object JSON for merge mode: s3://{S3_BUCKET}/{key}",
                    file=sys.stderr,
                )
        else:
            raise ValueError("mode must be 'list' or 'merge'")

    print(f"Processed {files_processed}/{len(keys)} files successfully.")
    return combined_list if mode == "list" else combined_dict


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Combine JSON files from an S3 prefix into one JSON file.")
    p.add_argument("--prefix", default="", help="S3 prefix (folder) to search, e.g. 'path/to/folder/'")
    p.add_argument(
        "--mode",
        choices=["list", "merge"],
        default="list",
        help="Combine as a JSON array (list) or merge objects (merge).",
    )
    p.add_argument(
        "--output",
        default="combined.json",
        help="Local output file path for combined JSON (default: combined.json)",
    )
    p.add_argument(
        "--output-s3-key",
        default=None,
        help="Optional S3 key to upload the combined JSON back to the same bucket.",
    )
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    data = combine_json(args.prefix, mode=args.mode)

    # Always write locally
    write_local_json(args.output, data)
    print(f"Wrote combined JSON locally to: {args.output}")

    # Optionally upload back to S3
    if args.output_s3_key:
        try:
            upload_s3_json(args.output_s3_key, data)
            print(f"Uploaded combined JSON to s3://{S3_BUCKET}/{args.output_s3_key}")
        except ClientError as e:
            print(f"Failed to upload combined JSON: {e}", file=sys.stderr)
            return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
