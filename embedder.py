from sentence_transformers import LoggingHandler, SentenceTransformer, CrossEncoder, util
import os
from sentence_transformers.util import cos_sim
from sentence_transformers.quantization import quantize_embeddings
import json
import re
import html
import hashlib
from ftfy import fix_text
import tiktoken
import boto3
from dotenv import load_dotenv, find_dotenv
from botocore.exceptions import ClientError
from langchain.text_splitter import SpacyTextSplitter
from combine_s3_json import combine_json
from combine_s3_json import list_s3_json_objects
import combine_s3_json
from simhash import Simhash, SimhashIndex
from datetime import datetime
from pathlib import Path
import lancedb
from lancedb.pydantic import LanceModel, Vector
from lancedb.embeddings import get_registry
import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd
from tqdm import tqdm
import io
import logging
import signal
import faulthandler
import sys
import torch
import numpy as np

# Load environment variables from .env file
dotenv_path = find_dotenv()
if not dotenv_path:
    print("Warning: .env file not found.")
else:
    load_dotenv(dotenv_path)
    print(f"Loaded environment variables from {dotenv_path}")



uri = "s3://ansleysawsbucket/lancedb/mydb"


AWS_REGION = os.getenv("AWS_REGION", "eu-west-2")
S3_BUCKET = os.getenv("S3_BUCKET", "")
S3_PREFIX = os.getenv("S3_PREFIX", "bbc/news/")
S3_OUTPUT_KEY = os.getenv("S3_OUTPUT_KEY")
if not S3_OUTPUT_KEY:
    if S3_PREFIX:
        S3_OUTPUT_KEY = (S3_PREFIX if S3_PREFIX.endswith('/') else S3_PREFIX + '/') + "combined.json"
    else:
        S3_OUTPUT_KEY = "combined.json"

#Ingest and normalise:
## Canonicalize urls (clean articleurl)
## Extract "description"s from the json file
## Dedupe: remove exact same articles, if its nearly the same keep primary copy and mark the other as aliases with simhash/ datasketch

# Test if json is one item, else combine 

# Always combine and write to local file, so we know what we're reading
# combine_json()  # Write to local "combined.json"

# Read the combined JSON from S3 if available; otherwise fall back
s3 = boto3.client("s3")
items = None

if S3_BUCKET:
    try:
        obj = s3.get_object(Bucket=S3_BUCKET, Key=S3_OUTPUT_KEY)
        text = obj["Body"].read().decode("utf-8")
        items = json.loads(text)
        print(f"Loaded combined JSON from s3://{S3_BUCKET}/{S3_OUTPUT_KEY}")
    except ClientError as e:
        code = e.response.get('Error', {}).get('Code', '')
        if code in ("NoSuchKey", "404", "NotFound"):
            print(f"S3 key not found: s3://{S3_BUCKET}/{S3_OUTPUT_KEY}; falling back.")
        else:
            print(f"Error reading s3://{S3_BUCKET}/{S3_OUTPUT_KEY}: {e}")

if items is None:
    # Try local combined fileß
    local_path = "combined.json"
    if os.path.exists(local_path):
        with open(local_path, "r", encoding="utf-8") as f:
            items = json.load(f)
        print(f"Loaded combined JSON from local file: {local_path}")
    else:
        # Compute in-memory from S3 source files if bucket/prefix provided
        if S3_BUCKET:
            items = combine_json(S3_BUCKET, S3_PREFIX, mode="list", exclude_key=S3_OUTPUT_KEY)
            print("Combined JSON in-memory from S3 source files.")
        else:
            raise SystemExit("No S3 bucket configured and no local combined.json found.")

# If items is a dict (merge mode), convert to list of values
if isinstance(items, dict):
    items = list(items.values())

# --- Extract the actual worded descriptions from the JSON ---
# The variable `descriptions` below is a list of the actual description texts (strings)
# or description objects (dicts), depending on the JSON structure.

descriptions = []
description_id_map = {}

for idx, it in enumerate(items):
    # If the item is a dict and has a "description" field
    if isinstance(it, dict) and "description" in it:
        desc = it["description"]
        # If the description is a string, that's the actual text
        if isinstance(desc, str):
            descriptions.append(desc)
            # Optionally, map by synthetic id
            description_id_map[f"item-{idx}"] = desc
        # If the description is a dict, try to extract the text field
        elif isinstance(desc, dict):
            # If it has a "text" field, use that; otherwise keep the dict
            if "text" in desc and isinstance(desc["text"], str):
                descriptions.append(desc["text"])
                if "id" in desc:
                    description_id_map[str(desc["id"])] = desc["text"]
                else:
                    description_id_map[f"item-{idx}"] = desc["text"]
            else:
                descriptions.append(desc)
                if "id" in desc:
                    description_id_map[str(desc["id"])] = desc
                else:
                    description_id_map[f"item-{idx}"] = desc
        else:
            # Unknown type, just add as is
            descriptions.append(desc)
            description_id_map[f"item-{idx}"] = desc
    # If the item itself is a dict with "id" and "text" fields (rare)
    elif isinstance(it, dict) and "id" in it and "text" in it:
        descriptions.append(it["text"])
        description_id_map[str(it["id"])] = it["text"]
    # If the item itself is a string, treat as description
    elif isinstance(it, str):
        descriptions.append(it)
        description_id_map[f"item-{idx}"] = it

# Now, `descriptions` is a list of the actual worded descriptions (strings or dicts).
# If you want only the raw text descriptions, you can filter:
worded_descriptions = [d if isinstance(d, str) else d.get("text") if isinstance(d, dict) and "text" in d else str(d) for d in descriptions]

# Build a simple id->description map aligned with dedupe ids (item-<i>)
description_id_map = {f"item-{i}": d for i, d in enumerate(worded_descriptions)}

# Example: print the first 5 actual worded descriptions
# print(worded_descriptions[:5])

def normalize(s: str) -> str:
    s = html.unescape(s).lower()
    s = re.sub(r'https?://\S+|www\.\S+', ' ', s)   # drop URLs
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def tokens(s: str):
    # word tokens + 3-gram chars for robustness
    t = re.findall(r"[a-z0-9]+", s)
    chars = [s[i:i+3] for i in range(len(s)-2)] if len(s) >= 3 else [s]
    return t + chars

def content_hash(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def dedupe_with_simhash(descriptions, hamming_k: int = 3):
    # Normalize and give each item an id
    items = []
    for i, d in enumerate(descriptions):
        # d may be a string or a dict
        if isinstance(d, str):
            txt = normalize(d)
            items.append({"id": f"item-{i}", "text": txt})
        elif isinstance(d, dict):
            # Try to get id and text
            if "id" in d and "text" in d:
                txt = normalize(d["text"])
                items.append({"id": str(d["id"]), "text": txt})
            elif "id" in d and "description" in d:
                txt = normalize(d["description"])
                items.append({"id": str(d["id"]), "text": txt})
            else:
                # Fallback: use index as id and stringified dict as text
                txt = normalize(str(d))
                items.append({"id": f"item-{i}", "text": txt})
        else:
            # Fallback: treat as string
            txt = normalize(str(d))
            items.append({"id": f"item-{i}", "text": txt})

    # Exact dedupe by SHA-256 of normalized text
    seen = {}
    exact_primary = []     # list of item dicts that survived exact dedupe
    alias_map = {}         # primary_id -> [alias_ids]
    for it in items:
        h = content_hash(it["text"])
        if h not in seen:
            seen[h] = it["id"]
            exact_primary.append(it)
            alias_map[it["id"]] = []
        else:
            alias_map[seen[h]].append(it["id"])   # exact dup becomes alias

    # Near-dup via SimHash
    pairs = [(it["id"], Simhash(tokens(it["text"]))) for it in exact_primary]
    index = SimhashIndex(pairs, k=hamming_k)

    chosen_primary = set()
    final_primary_ids = []

    for pid, ph in pairs:
        if pid in chosen_primary:
            continue
        near = set(index.get_near_dups(ph))
        final_primary_ids.append(pid)
        chosen_primary.update(near)
        for alias_id in sorted(near - {pid}):
            alias_map[pid].append(alias_id)

    # removing empty alias list
    alias_map = {p: sorted(list(set(a))) for p, a in alias_map.items() if a}

    return final_primary_ids, alias_map

# Helper: get the actual worded description for a given id
def get_description_by_id(final_primary_id):
    return description_id_map.get(final_primary_id)

def to_f32_list(x):
    if x is None:
        return None
    if isinstance(x, list):
        return [float(v) for v in x]
    try:
        return np.asarray(x, dtype=np.float32).tolist()
    except Exception:
        return list(x)


# Chunking (spacy, tiktoken)
## Split content into 800-1200 tokens (LENGTH OF CHUNK)  with 10-15% overlap (end of sentence appear at the start of the next)
enc = tiktoken.get_encoding("cl100k_base")
def tokenize(s: str): return enc.encode(s)
def detok_count(s: str): return len(tokenize(s))

def fix_and_split_para(raw:str):
    txt = fix_text(raw)
    txt = txt.replace("\r\n", "\n").strip()
    txt = re.sub(r"\n\s*\n+", "\n\n", txt)
    paras = [p.strip() for p in txt.split("\n\n") if p.strip()]
    seen = set(); out = []
    for p in paras:
        h = hashlib.sha256(p.encode("utf-8")).hexdigest()
        if h not in seen:
            out.append(p); seen.add(h)
    return out


def pack_paragraphs(paragraphs, max_tokens=700,overlap_paras=1,min_merge_len=60):
    normalized=[] #Where short paras are combined
    buffer=""
    for p in paragraphs:
        if len(p)<min_merge_len:
            buffer=(buffer+" "+p).strip()
        else:
            if buffer:
                normalized.append(buffer); buffer=""
            normalized.append(p)
    if buffer: normalized.append(buffer)

    chunks, current, cur_tokens = [],[],0
    for p in normalized:
        t=detok_count(p)
        if cur_tokens+t <= max_tokens or not current:
            current.append(p); cur_tokens +=t
        else:
            chunks.append("\n\n".join(current))
            overlap = current[-overlap_paras:] if overlap_paras > 0 else []
            current = overlap + [p]
            cur_tokens = sum(detok_count(x) for x in current)
    if current:
        chunks.append("\n\n".join(current))
    return chunks


# Embed and index (sentence transformer/transformer)

## Create embeddings for each chunk
## Store vectors in FAISS or use a vectorDB

# Use a smaller, CPU-friendly model and standard encode API
dimensions = 512
MODEL = SentenceTransformer("mixedbread-ai/mxbai-embed-large-v1", truncate_dim=dimensions, device="mps")

def zero_vec(v):
    if v is None:
        return True

def write_parquet(path: str, records: list) -> None:
    # Convert list of dicts to DataFrame, handle lists (e.g. embedding) as arrays
    df = pd.DataFrame(records)
    print("Converted dicts to DF, handling list as array")
    # Ensure embedding is stored as a list/array
    table = pa.Table.from_pandas(df, preserve_index=False)
    print("Stored embeddings")
    pq.write_table(table, path)

def upload_parquet_to_s3(bucket: str, key: str, records: list) -> None:
    df = pd.DataFrame(records)
    table = pa.Table.from_pandas(df, preserve_index=False)
    buf = io.BytesIO()
    pq.write_table(table, buf)
    buf.seek(0)
    s3 = boto3.client("s3")
    s3.put_object(Bucket=bucket, Key=key, Body=buf.getvalue(), ContentType="application/octet-stream")

# retrieval (hybrid)

## vector search: top-k
## BM25 search, rerank top 50 with cross encoder

# generation
## build a prompt with only the top k passages used

# evaluation
## Track retrieval quality (hit rate@k: what % where at least one relevant chunk appears in top k retrieved item), 
## latency (how long it takes between each), dedupe rate (share of ingested items that are the same), freshness (age of docs)

if __name__ == "__main__":

    # Enable faulthandler for SIGQUIT (Ctrl-\) to get a traceback
    faulthandler.enable()
    if hasattr(signal, "SIGQUIT"):
        faulthandler.register(signal.SIGQUIT, file=sys.stderr, all_threads=True)
        logging.info("Faulthandler enabled for SIGQUIT (Ctrl-\\). Send SIGQUIT to print a traceback.")

    run_id = datetime.utcnow().isoformat(timespec="seconds").replace(":", "-")
    logging.info(f"Heartbeat: Starting deduplication with simhash at {run_id}")
    # Dedupe using the normalized, textual descriptions list
    final_primary_ids, alias_map = dedupe_with_simhash(worded_descriptions)
    logging.info(f"Heartbeat: Deduplication complete. {len(final_primary_ids)} primary IDs found.")

    chunked_record = []
    logging.info("Heartbeat: Starting chunking of documents.")
    for pid in tqdm(final_primary_ids, desc="Chunking documents"):
        desc = get_description_by_id(pid)
        if not isinstance(desc, str):
            desc = str(desc) if desc is not None else ""
        paragraphs = fix_and_split_para(desc)
        chunks = pack_paragraphs(paragraphs, max_tokens=600, overlap_paras=1)
        for i, c in enumerate(chunks):
            chunked_record.append({
                "chunk_id": f"{pid}#c{i:04d}",
                "doc_id": pid,
                "text": c,
                "len": len(c),
                "chunker": {"max_tokens": 600, "overlap_paras": 1},
                "run_id": run_id,
                "source_key": f"s3://{S3_BUCKET}/{S3_OUTPUT_KEY}" if S3_BUCKET else "local:combined.json",
            })
    print("chunk records:", len(chunked_record))
    # Remove the embedding filter since embeddings haven't been created yet
    logging.info(f"Heartbeat: Chunking complete. {len(chunked_record)} chunks created.")

    chunk_texts = [r["text"] for r in chunked_record]
    # Optional limit for testing
    logging.info("Heartbeat: Starting embedding of chunks.")
    vectors = []
    batch_size = int(os.getenv("EMBED_BATCH", "8"))
    for i in tqdm(range(0, len(chunk_texts), batch_size), desc="Embedding chunks"):
        batch = chunk_texts[i:i+batch_size]
        print(f"Batch {i} : \n")
        batch_vectors = MODEL.encode(
            batch,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
 
        # for i in len(batch_vectors):
        #     if batch_vectors[i][0] ==0:
        #         print(f" No vector generated for the chunk : \n\n {batch[i]} ")
        # Replace any NaNs to avoid serialization errors
        # if np.isnan(batch_vectors).any():
        #     batch_vectors = np.nan_to_num(batch_vectors, nan=0.0)
        vectors.extend(batch_vectors.tolist())
    with open("vectors.json", "w") as f:
        json.dump(vectors, f)   
    logging.info("Heartbeat: Embedding complete. Attaching embeddings to records.")
    for r, emb in tqdm(zip(chunked_record, vectors), desc="Attaching embeddings", total=len(chunked_record)):
        r["embedding"] = to_f32_list(emb)
        r["embedding_model"] = "embeddinggemma-300m"
    Path("embeddings").mkdir(parents=True, exist_ok=True)
    local_path = f"embeddings/embeddings-{run_id}.parquet"
    write_parquet(local_path, chunked_record)
    logging.info(f"Heartbeat: Wrote {len(chunked_record)} records to {local_path}")
    print(f"Wrote {len(chunked_record)} records to {local_path}")
    table_name = "embeddings_table"
    db = lancedb.connect(uri)
    if db is not None:
        logging.info(f"Heartbeat: Writing to LanceDB table '{table_name}'")
        tbl = db.create_table(table_name, data=chunked_record, mode="overwrite")
        # Create an index on the embedding column; handle API differences by trying simple call
        try:
            tbl.create_fts_index("text", use_tantivy=False)
            tbl.create_index(vector_column_name="embedding", num_partitions=2, num_sub_vectors=4)

        except TypeError:
            try:
                tbl.create_index(metric="cosine")
            except Exception as e:
                logging.warning(f"Index creation skipped: {e}")
        logging.info(f"Heartbeat: LanceDB table '{table_name}' write complete.")

    if S3_BUCKET:
        base = (S3_PREFIX.rstrip("/") + "/") if S3_PREFIX else ""
        s3_key = f"{base}embeddings/run={run_id}/embeddings.parquet"
        logging.info(f"Heartbeat: Uploading embeddings to s3://{S3_BUCKET}/{s3_key}")
        upload_parquet_to_s3(S3_BUCKET, s3_key, chunked_record)
        logging.info(f"Heartbeat: Uploaded embeddings to s3://{S3_BUCKET}/{s3_key}")
        print(f"Uploaded embeddings to s3://{S3_BUCKET}/{s3_key}")
