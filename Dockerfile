# structllm-advisory - container for the RAG pipeline.
# The LLM (Ollama) runs on the host; this container holds the code and talks to
# it over the host network, keeping the image small (no model weights inside).

FROM python:3.12-slim

# Minimal system deps; build-essential covers wheels that need compiling.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first so this layer caches when only source changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir sentence-transformers

# Copy the project source and the converted real data.
COPY src/ ./src/
COPY data/real/products.jsonl ./data/real/products.jsonl
COPY data/synthetic/ ./data/synthetic/
COPY examples/ ./examples/

ENV PYTHONPATH=/app/src
# On Docker Desktop (Windows/Mac) the host machine is reachable at this name,
# so the container can call the Ollama server running on your PC.
ENV OLLAMA_HOST=http://host.docker.internal:11434

# Default command runs the real-data demo. Override at run time if needed.
CMD ["python", "examples/real_data_demo.py"]
