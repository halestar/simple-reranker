FROM python:3.11-slim

ARG ARCHITECTURE=cpu

RUN apt-get update && apt-get install -y \
    build-essential git wget curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

# Install app deps from PyPI
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --index-url https://download.pytorch.org/whl/${ARCHITECTURE} torch


COPY main.py .

ENV RERANK_PORT=8080

EXPOSE 8080
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
