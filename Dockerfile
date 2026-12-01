FROM python:3.11-slim

WORKDIR /app

# CPU-only torch wheel (much smaller than the default CUDA build).
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Server mode by default. Override with -e MODE=baseline or -e MODEL=distilbert.
ENV MODE=batching MODEL=mock MAX_BATCH_SIZE=32 MAX_WAIT_MS=10
EXPOSE 8000
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]

# Benchmark instead of serving:
#   docker run --rm -v "$PWD/bench/results:/app/bench/results" batching ./bench.sh all
