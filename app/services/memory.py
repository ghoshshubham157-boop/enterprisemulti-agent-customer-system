"""
Pinecone policy retrieval and thread-isolated semantic memory.
OpenRouter is used for embedding generation.
"""

import hashlib
import time
import math
import requests

from functools import lru_cache
from app.config import settings

# Pinecone vector dimension
DIM = 2048


# --------------------------------
# 1. Pinecone client
# --------------------------------

@lru_cache(maxsize=1)
def client():

    from pinecone import Pinecone

    if not settings.pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is required")

    return Pinecone(api_key=settings.pinecone_api_key)


# --------------------------------
# 2. Create or connect Pinecone index
# --------------------------------

def ensure_index():

    from pinecone import ServerlessSpec

    pc = client()

    if settings.pinecone_index not in pc.list_indexes().names():

        pc.create_index(
            name=settings.pinecone_index,
            dimension=DIM,
            metric="cosine",
            spec=ServerlessSpec(
                cloud=settings.pinecone_cloud,
                region=settings.pinecone_region
            )
        )

    for _ in range(60):

        info = pc.describe_index(settings.pinecone_index)

        if info.dimension != DIM:
            raise RuntimeError(
                f"Pinecone index has dimension {info.dimension}; expected {DIM}"
            )

        if info.status.get("ready"):
            return pc.Index(settings.pinecone_index)

        time.sleep(2)

    raise RuntimeError(
        "Pinecone index not ready within 120 seconds"
    )


# --------------------------------
# 3. Cached Pinecone index
# --------------------------------

@lru_cache(maxsize=1)
def index():

    return ensure_index()


# --------------------------------
# 4. OpenRouter embedding function
# --------------------------------

def embedding(text):

    api_key = settings.openrouter_api_key
    model = settings.openrouter_embed_model

    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is required")

    url = "https://openrouter.ai/api/v1/embeddings"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": model,
        "input": text
    }

    response = requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=60
    )

    response.raise_for_status()

    result = response.json()

    vector = result["data"][0]["embedding"]

    if len(vector) != DIM:
        raise RuntimeError(
            f"Embedding dimension mismatch: "
            f"received {len(vector)}, expected {DIM}. "
            f"Check your OpenRouter embedding model."
        )

    # Normalize embedding vector
    magnitude = math.sqrt(sum(x * x for x in vector))

    if magnitude == 0:
        raise RuntimeError("Invalid zero embedding vector")

    vector = [x / magnitude for x in vector]

    return vector


# --------------------------------
# 5. Seed company policies
# --------------------------------

def seed_policies(docs):

    idx = index()

    for doc in docs:

        content = f"{doc['title']}\n{doc['body']}"

        idx.upsert(
            vectors=[
                {
                    "id": str(doc["id"]),
                    "values": embedding(content),
                    "metadata": {
                        "text": content,
                        "title": doc["title"]
                    }
                }
            ],
            namespace="company-policy"
        )

    return {
        "indexed": len(docs),
        "namespace": "company-policy"
    }


# --------------------------------
# 6. Search company policies
# --------------------------------

def search_policies(question, top_k=4):

    result = index().query(
        vector=embedding(question),
        top_k=top_k,
        include_metadata=True,
        namespace="company-policy"
    )

    return [
        m.metadata["text"]
        for m in result.matches
        if m.metadata and m.metadata.get("text")
    ]


# --------------------------------
# 7. Store customer memory
# --------------------------------

def upsert_fact(thread_id, key, value):

    """Stable vector ID overwrites old preference when updated; scoped by thread."""

    text = f"{key}: {value}"

    vector_id = hashlib.sha256(
        f"{thread_id}:{key}".encode()
    ).hexdigest()

    index().upsert(
        vectors=[
            {
                "id": vector_id,
                "values": embedding(text),
                "metadata": {
                    "text": text,
                    "thread_id": thread_id,
                    "key": key
                }
            }
        ],
        namespace="customer-memory"
    )


# --------------------------------
# 8. Search customer memories
# --------------------------------

def search_memories(thread_id, question, top_k=5):

    result = index().query(
        vector=embedding(question),
        top_k=top_k,
        include_metadata=True,
        namespace="customer-memory",
        filter={
            "thread_id": {
                "$eq": thread_id
            }
        }
    )

    return [
        m.metadata["text"]
        for m in result.matches
        if m.metadata and m.metadata.get("text")
    ]