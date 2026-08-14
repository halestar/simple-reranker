# Simple Re-Ranker

A very fast, Docker-deployable reranker that implements the [Coherence Rerank API (v1)](https://docs.cohere.com/v1/reference/rerank) endpoint 
at the endpoint /v1/rerank. This works great as a reranker for Open Webui, or any rag system that uses an inference engine without a rerank 
endpoint (I'm looking at you, [ollama](https://github.com/ollama/ollama/issues/3368)). This was built to be used in a cpu-only-environment, 
using a cpu-centric installation of torch, but it can be changed to use a GPU just as easily. It also supports an API key through the 
header's `Authorization Bearer <token>`.

## API

The system only has two endpoint defined:

**GET /health**
**Returns:**
```json
{
    "ok": true,
    "model": <default model>,
    "max_concurrent": <max concurrent requests>,
    "max_documents": <max documents per query>,
}
```

**POST /v1/rerank**

This API endpoint follows the [Coherence Rerank API (v1)](https://docs.cohere.com/v1/reference/rerank) endpoint specification. It uses 
all the provided input fields and returns the expected return, so it can be used as a drop-in replacement for any application that uses
the standard OpenAI or Coherence rerank endpoint, including Open WebUI.

This is the bare-minium required for a rerank call:

```json
{
    "query": "User question",
    "documents":
    [
        "document excerpt 0",
        "document excerpt 1",
        "document excerpt 2",
        "document excerpt 3"
    ]
}
```

**Returns:**
```json
{
    "id": <uuid>,
    "results":
    [
        { "index": 3, "relevance_score": 0.0025 },
        { "index": 0, "relevance_score": 1.0025 },
        { "index": 1, "relevance_score": 2.0025 },
    ]
}
```

## Environmental Variables

The following environmental variables are available both through docker and python.


|Variable|Default|Description|
|--------|-------|-----------|
|RERANK_PORT|8080|Port that the reranker api is listening on|
|RERANK_MODEL|cross-encoder/ms-marco-MiniLM-L-6-v2|Default model to use for reranking|
|MAX_DOCUMENTS|50|Max number of documents that a rerank call can contain|
|MAX_CONCURRENT|4|May number of concurrent threads that the API can use|
|MAX_MODELS_IN_MEMORY|3|Max number of different models that the application will hold in memory before it unloads the last-used one|
|RERANK_API_KEY||Optional secret key for authorization|
|RERANK_ARCHITECTURE|cpu|The architecture of the sentence_transformers to use. You can get the complete list from https://download.pytorch.org/whl|

## Running in Python

To run the api directly on a computer, first clone this repo and cd into the directory.  Once there, build the venv environment and install all the requirements.

```sh
python -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Next, install the appropiate torch for your archivecture. You can find all the available architectures at https://download.pytorch.org/whl. For example for a cpu-only torch:

```sh
pip install --index-url https://download.pytorch.org/whl/cpu torch
```

For a cuda-python:

```sh
pip install --index-url cuda-python torch
```

To run the endpoint:

```sh
uvicorn main:app
```

You can then send your requests to http://127.0.0.1:8080/v1/rerank

## Running in Docker

Running a Docker-based image is easy as well. If you clone this repo you will find a Dockerfile to create the image, or a docker-compose.yaml file to use  to build the image. Here is the easiest docker compose file that will build the image:

```yaml
services:
    reranker:
        build:
            context: .
            dockerfile: Dockerfile
            args:
                ARCHITECTURE: ${RERANK_ARCHITECTURE:-cpu}
        ports:
            - "8080:8080"
        container_name: reranker
        restart: unless-stopped
        environment:
            - RERANK_PORT
            - RERANK_MODEL
            - MAX_DOCUMENTS
            - MAX_CONCURRENT
            - MAX_MODELS_IN_MEMORY
            - RERANK_API_KEY
            - RERANK_ARCHITECTURE

```

Also rename the appropiate env.archicture.example, such as `env.cpu.example` to `.env`
