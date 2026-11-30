FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY rag ./rag
COPY data/testset.jsonl ./data/testset.jsonl
EXPOSE 8000
# Download the laws and build the index on first start (cached in the mounted volumes).
CMD ["sh", "-c", "python -m rag download && ( [ -f index/meta.json ] || python -m rag ingest ) && python -m rag serve"]
