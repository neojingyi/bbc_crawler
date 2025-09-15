import os
import logging
from typing import List

import boto3
from botocore.exceptions import BotoCoreError, ClientError

try:
    # Optional: load .env if present
    from dotenv import load_dotenv, find_dotenv
    load_dotenv(find_dotenv())
except Exception:
    # dotenv is optional; ignore if not available
    pass


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)sZ\tlevel=%(levelname)s\tmsg=%(message)s"
)


AWS_REGION = os.getenv("AWS_REGION", "eu-west-2")
DDB_TABLE = os.getenv("DDB_TABLE", "CrawledPages")


def get_table_key_attributes(dynamodb_resource, table_name: str) -> List[str]:
    """
    Return the list of key attribute names (partition key, and optionally sort key)
    for the given DynamoDB table by inspecting its KeySchema.
    """
    client = dynamodb_resource.meta.client
    desc = client.describe_table(TableName=table_name)
    key_schema = desc.get("Table", {}).get("KeySchema", [])
    key_attrs = [k["AttributeName"] for k in key_schema]
    if not key_attrs:
        raise RuntimeError(f"No KeySchema found for table {table_name}")
    return key_attrs


def clear_dynamodb_table(table_name: str, region: str) -> int:
    """
    Delete all items from a DynamoDB table by scanning and batch deleting by keys.

    Returns the number of items deleted.
    """
    session = boto3.Session(region_name=region)
    dynamodb = session.resource("dynamodb")
    table = dynamodb.Table(table_name)

    try:
        key_attrs = get_table_key_attributes(dynamodb, table_name)
        logging.info(f"table={table_name} keys={key_attrs}")
    except (BotoCoreError, ClientError) as e:
        logging.error(f"Failed to describe table {table_name}: {e}")
        raise

    projection_expr = ", ".join(key_attrs)
    deleted = 0
    last_evaluated_key = None

    while True:
        scan_kwargs = {"ProjectionExpression": projection_expr}
        if last_evaluated_key:
            scan_kwargs["ExclusiveStartKey"] = last_evaluated_key

        try:
            resp = table.scan(**scan_kwargs)
        except (BotoCoreError, ClientError) as e:
            logging.error(f"Scan failed on table {table_name}: {e}")
            raise

        items = resp.get("Items", [])
        if items:
            # Use batch_writer for efficient deletion
            try:
                with table.batch_writer(overwrite_by_pkeys=key_attrs) as batch:
                    for item in items:
                        key = {k: item[k] for k in key_attrs if k in item}
                        if len(key) != len(key_attrs):
                            # Shouldn't happen with projection, but guard just in case
                            logging.warning(f"Skipping item missing key(s): {item}")
                            continue
                        batch.delete_item(Key=key)
                        deleted += 1
            except (BotoCoreError, ClientError) as e:
                logging.error(f"Batch delete failed: {e}")
                raise

        last_evaluated_key = resp.get("LastEvaluatedKey")
        if not last_evaluated_key:
            break

    return deleted


if __name__ == "__main__":
    if not DDB_TABLE:
        raise SystemExit("DDB_TABLE env var must be set")

    logging.info(f"Clearing all items from DynamoDB table {DDB_TABLE} in {AWS_REGION}...")
    try:
        total_deleted = clear_dynamodb_table(DDB_TABLE, AWS_REGION)
        logging.info(f"done table={DDB_TABLE} deleted_items={total_deleted}")
    except Exception as e:
        logging.error(f"Failed to clear table {DDB_TABLE}: {e}")
        raise


