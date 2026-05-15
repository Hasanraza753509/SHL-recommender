FROM python:3.11-slim

WORKDIR /app

# System deps for FAISS
RUN apt-get update && apt-get install -y \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY . .

# Ensure data directory exists and fallback catalog is available
RUN mkdir -p data && \
    (cp catalog_fallback.json data/catalog_fallback.json 2>/dev/null || true)

# Pre-build the FAISS index using the fallback catalog
RUN python build_index.py

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
