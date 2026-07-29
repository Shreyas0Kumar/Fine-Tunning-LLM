# ORACC-Assist — CPU image for the RAG chatbot demo.
# Build:  docker build -t oracc-assist .
# Run:    docker run -p 7860:7860 -v $PWD/data:/app/data -v $PWD/oracc_index:/app/oracc_index oracc-assist
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/app/.hf_cache \
    GRADIO_SERVER_NAME=0.0.0.0

WORKDIR /app

# System deps for faiss / tokenizers wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git && \
    rm -rf /var/lib/apt/lists/*

# Install a CPU torch build first to avoid pulling CUDA wheels, then the rest.
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 7860
CMD ["python", "-m", "app.demo"]
