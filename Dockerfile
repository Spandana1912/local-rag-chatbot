# Ask My Documents — local RAG chat app
# Build:  docker build -t ask-my-documents .
# Run:    docker run -p 8501:8501 -v $(pwd)/chroma_db:/app/chroma_db ask-my-documents
# Note: Ollama must be reachable (host network or sibling container).

FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config.py ingestion.py retrieval.py generation.py evaluation.py app.py ./
COPY run_eval.py ./

EXPOSE 8501

HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
