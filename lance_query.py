import os
import lancedb
from lancedb.embeddings import get_registry
from lancedb.index import FTS
import logging
from sentence_transformers import SentenceTransformer
import getpass
from sentence_transformers import LoggingHandler, SentenceTransformer, CrossEncoder, util
from typing import Union, List
from pydantic import BaseModel
from fastapi import Query
from fastapi import FastAPI

app = FastAPI(title="LanceDB Query API", description="API for querying embeddings using LanceDB")

# os.environ["OPENAI_API_KEY"] = getpass.getpass()

# Initialize database connection and embedding function
uri = "s3://ansleysawsbucket/lancedb/mydb"
db = lancedb.connect(uri)
table = db.open_table("embeddings_table")
table.to_pandas().head()

dimensions = 512
embedding_function = SentenceTransformer("mixedbread-ai/mxbai-embed-large-v1", truncate_dim=dimensions, device="mps")
embedding_function.half() 

# Pydantic models for request/response
class QueryRequest(BaseModel):
    query: str
    limit: int = 5

class QueryResponse(BaseModel):
    query: str
    results: List[str]
    count: int

def pretty_print(docs):
    for i, doc in enumerate(docs):
        print(f"Rank {i} Doc: \n\n")
        print(doc + "\n\n\n")

@app.get("/")
def root():
    return {"message": "LanceDB Query API is running"}

@app.post("/query", response_model=QueryResponse)
async def query_embeddings(request: QueryRequest):
    """
    Query the embeddings table using hybrid search
    """
    try:
        # Encode the query
        query_vector = embedding_function.encode([request.query], convert_to_numpy=True, normalize_embeddings=True)
        
        # Perform hybrid search
        docs = table.search(query_type="hybrid").vector(query_vector).text(request.query).limit(request.limit).to_pandas()["text"].to_list()
        
        # Log results
        logging.info(f"Query: {request.query}")
        logging.info(f"Found {len(docs)} documents")
        pretty_print(docs)
        
        return QueryResponse(
            query=request.query,
            results=docs,
            count=len(docs)
        )
    except Exception as e:
        logging.error(f"Error processing query: {str(e)}")
        raise

@app.get("/table-info")
async def get_table_info():
    """
    Get information about the embeddings table
    """
    try:
        df = table
        return {
            "table_name": "embeddings_table",
            "total_rows": len(df),
            "columns": list(df.columns),
            "sample_data": df.head().to_dict('records') if len(df) > 0 else []
        }
    except Exception as e:
        logging.error(f"Error getting table info: {str(e)}")
        raise

# how to use:
# Go to http://localhost:8000/docs#/default/query_embeddings_query_post
# Click on POST /query --> try it out
# str_query = "How much has the number of drones and missile fired by Russia increased?"