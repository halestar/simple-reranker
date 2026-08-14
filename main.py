from typing import List, Optional, Any, Dict
import asyncio
import os
import logging
import uuid
from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel, Field
from sentence_transformers import CrossEncoder
import uvicorn
from collections import OrderedDict


MODEL_NAME = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
MAX_DOCUMENTS = int(os.getenv("MAX_DOCUMENTS", "50"))
MAX_CONCURRENT = int(os.getenv("MAX_CONCURRENT", "4"))
MAX_MODELS_IN_MEMORY = int(os.getenv("MAX_MODELS_IN_MEMORY", "3"))
API_KEY = os.getenv("RERANK_API_KEY", "")  # if set, require X-API-Key header
PORT = int(os.environ.get("RERANK_PORT", "8080"))
DEVICE = os.getenv("RERANK_ARCHITECTURE", "cpu")

sem = asyncio.Semaphore(MAX_CONCURRENT)
model_cache_lock = asyncio.Lock()

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("reranker")


app = FastAPI(title="Reranker Service", version="1.0")

model_cache: OrderedDict[str, CrossEncoder] = OrderedDict()

def load_cross_encoder(model_name: str) -> CrossEncoder:
    return CrossEncoder(model_name, device=DEVICE)

# preload default model
model_cache[MODEL_NAME] = load_cross_encoder(MODEL_NAME)

class RerankRequest(BaseModel):
    query: str
    documents: List[str|dict]
    model: str = MODEL_NAME
    top_n: int = 5
    rank_fields: List[str] = Field(default_factory=list)
    return_documents: bool = False
    max_chunks_per_doc: int = 10

    def pairs(self):
        pairs = []
        for doc in self.documents:
            if isinstance(doc, str):
                text = doc
            else:
                text_fields = []
                for field in self.rank_fields:
                    if field in doc:
                        text_fields.append(doc[field])
                text = ", ".join(text_fields)
            if not text:
                continue
            pairs.append([self.query,text])
        return pairs


class RerankResult(BaseModel):
    index: int
    relevance_score: float
    document: str | dict | None = None

class RerankResponse(BaseModel):
    results: List[RerankResult]
    id: str | None = None
    meta: dict | None = None

async def get_model(model_name: str) -> CrossEncoder:
    if model_name in model_cache:
        model_cache.move_to_end(model_name)
        return model_cache[model_name]

    async with model_cache_lock:
        # check again after acquiring lock
        if model_name in model_cache:
            model_cache.move_to_end(model_name)
            return model_cache[model_name]

        log.info(f"Loading model: {model_name}")
        loaded_model = await asyncio.to_thread(load_cross_encoder, model_name)
        model_cache[model_name] = loaded_model
        model_cache.move_to_end(model_name)

        if len(model_cache) > MAX_MODELS_IN_MEMORY:
            evicted_name, _ = model_cache.popitem(last=False)
            log.info(f"Evicted model from cache: {evicted_name}")

        return loaded_model

def _check_authorization(authorization: Optional[str]):
    if API_KEY:
        if not authorization or not authorization.startswith("Bearer ") or authorization.split(" ",1)[1] != API_KEY:
            raise HTTPException(status_code=401, detail="Unauthorized")


@app.get("/health")
def health():
    return {
        "ok": True,
        "model": MODEL_NAME,
        "max_concurrent": MAX_CONCURRENT,
        "max_documents": MAX_DOCUMENTS,
    }


@app.post("/v1/rerank", response_model=RerankResponse)
async def rerank(req: RerankRequest, authorization: Optional[str] = Header(None)):
    # Check for the API key
    _check_authorization(authorization)

    # Generate the index
    session_id = uuid.uuid4()
    sessionStr = f"[Session {session_id}]:"
    log.info(f"{sessionStr} Starting call to /v1/rerank")
    log.info(f"{sessionStr} query is {req.query}")
    log.info(sessionStr + " received " + str(len(req.documents)) + " documents")

    # Make sure there is at least 5 characters in the query
    if len(req.query) < 5:
        log.error(f"{sessionStr} Query is too short.")
        raise HTTPException(status_code=400, detail="Query too short")
    # If there are no documents, then return an empty result.
    if not req.documents:
        log.info(f"{sessionStr} No documents passed, so passing empty list.")
        return RerankResponse(results=[])
    # Also, make sure that we're not checking too many documents.
    if len(req.documents) > MAX_DOCUMENTS:
        log.error(f"{sessionStr} Too many documents.")
        raise HTTPException(status_code=400, detail=f"Too many documents (max {MAX_DOCUMENTS})")

    # Our top_ is going to be at least 1 and at most the number passed (default 5) or the total number of documents
    top_n = max(1, min(req.top_n, len(req.documents)))
    log.info(f"{sessionStr} top_n is {top_n}.")

    # Next, check that if the documents is a dic, we also have a list of rank_fields
    if all(isinstance(item, dict) for item in req.documents):
        if not req.rank_fields:
            log.error(f"{sessionStr} Using dict as documents, but no rank_fields set")
            raise HTTPException(status_code=400, detail="If passing document objects you must specify the text fields in the rank_fields property")

    # Now we run the model.predict function on each of the pairs in the request
    current_model = await get_model(req.model)
    pairs = req.pairs()
    log.info(f"{sessionStr} Passing Pairs: {pairs}.")
    async with sem:
        raw_scores = await asyncio.to_thread(current_model.predict, pairs)

    # Convert raw scores to standard floats
    raw_scores = [float(score) for score in raw_scores]
    log.info(f"{sessionStr} raw scores: {raw_scores}")

    # Min-Max Normalization to scale scores between 0.0 and 1.0 relative to this batch
    if len(raw_scores) > 1:
        min_score = min(raw_scores)
        max_score = max(raw_scores)
        score_range = max_score - min_score
        if score_range > 1e-9:
            normalized_scores = [(s - min_score) / score_range for s in raw_scores]
        else:
            normalized_scores = [1.0 for _ in raw_scores]
    else:
        normalized_scores = [1.0] if raw_scores else []

    log.info(sessionStr + " reranking results: [" + ",".join(map(str,raw_scores)) + "]")
    order = sorted(range(len(raw_scores)), key=lambda i: float(raw_scores[i]), reverse=True)[:top_n]

    results = []
    result_logs = []
    for rank,idx in enumerate(order, start=1):
        result_logs.append(f"index: {idx}, raw_score: {raw_scores[idx]:.4f}, normalized: {normalized_scores[idx]:.4f}")
        results.append(RerankResult(
            index=idx,
            relevance_score=normalized_scores[idx],
            document=req.documents[idx] if req.return_documents else None
        ))
    log.info(sessionStr + " returning " + "\n".join(result_logs))
    return RerankResponse(results=results, id=str(session_id))

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=PORT, log_level="info")
