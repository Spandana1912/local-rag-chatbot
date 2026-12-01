# Ask My Documents Pro — Local RAG Chatbot

A privacy-focused **Retrieval-Augmented Generation (RAG)** application that lets you interact with your own documents using locally hosted language models.

Upload documents, ask questions, and receive context-aware answers powered by **Ollama, ChromaDB, and a hybrid retrieval pipeline**. Your documents and model inference remain on your local machine.

---

## Key Features

| Feature | Implementation |
|---|---|
| **Document Support** | PDF, DOCX, TXT, Markdown, JSON, and CSV |
| **Document Chunking** | Sentence-aware chunking with sentence overlap and page metadata |
| **Vector Database** | ChromaDB for storing and retrieving document embeddings |
| **Embedding Model** | `nomic-embed-text` through Ollama |
| **Hybrid Retrieval** | Dense vector search combined with BM25 keyword search |
| **Result Ranking** | Reciprocal Rank Fusion (RRF) |
| **Query Enhancement** | Multi-query expansion and contextual query rewriting |
| **Advanced Retrieval** | Optional HyDE (Hypothetical Document Embeddings) |
| **Response Generation** | `llama3.2` through Ollama |
| **Conversation Context** | Multi-turn conversation history |
| **Evaluation** | Retrieval hit rate, faithfulness, answer relevance, and latency metrics |

---

## Architecture

```text
                 DOCUMENT INGESTION
                         |
                  Uploaded Files
                         |
                    ingestion.py
                         |
              Text Extraction & Chunking
                         |
                 Ollama Embeddings
                  (nomic-embed-text)
                         |
                     ChromaDB
                         |
                         |
USER QUERY               |
    |                    |
    v                    |
retrieval.py             |
    |                    |
Query Rewriting          |
    |                    |
Multi-Query Expansion    |
    |                    |
    +------ Hybrid Search+
               |
       +-------+-------+
       |               |
   Vector Search    BM25 Search
       |               |
       +-------+-------+
               |
       Reciprocal Rank Fusion
               |
               v
         Retrieved Context
               |
               v
         generation.py
               |
        Ollama (llama3.2)
               |
               v
        Grounded Response
```

---

## Project Structure

```text
local-rag-chatbot/
│
├── app.py                  # Streamlit application
├── config.py               # Central configuration
├── ingestion.py            # Document extraction and chunking
├── retrieval.py            # Hybrid retrieval pipeline
├── generation.py           # Response generation
├── evaluation.py           # Evaluation metrics
├── run_eval.py              # Evaluation runner
│
├── tests/                   # Unit tests
│
├── requirements.txt         # Python dependencies
├── .gitignore
└── README.md
```

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| LLM Runtime | Ollama |
| Chat Model | Llama 3.2 |
| Embedding Model | Nomic Embed Text |
| Vector Database | ChromaDB |
| Keyword Retrieval | BM25 |
| Ranking | Reciprocal Rank Fusion |
| Testing | Pytest |

---

## Getting Started

### 1. Prerequisites

- Python 3.11 or later
- [Ollama](https://ollama.com/download) installed and running
- Git

### 2. Download the Models

Pull the required models using Ollama:

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

### 3. Clone the Repository

```bash
git clone https://github.com/Spandana1912/local-rag-chatbot.git

cd local-rag-chatbot
```

### 4. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows**
```bash
venv\Scripts\activate
```

**Linux / macOS**
```bash
source venv/bin/activate
```

### 5. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Run the Application

Make sure Ollama is running, then execute:

```bash
streamlit run app.py
```

The application will open in your browser.

---

## Testing

Run the unit test suite:

```bash
python -m pytest tests/ -v
```

---

## Evaluation

The project includes an evaluation pipeline to assess retrieval and response quality.

Run the evaluation script:

```bash
python run_eval.py
```

The evaluation covers:

- **Retrieval Hit Rate:** Whether relevant documents are retrieved.
- **Precision@K:** Relevance of the retrieved results.
- **Mean Reciprocal Rank:** Ranking quality of relevant results.
- **Faithfulness:** Whether generated answers are supported by retrieved context.
- **Answer Relevance:** How well the response addresses the question.
- **Latency:** Retrieval and generation execution time.

---

## Privacy

This project is designed around local document processing and inference:

- Documents are stored in a local ChromaDB database.
- Embeddings are generated using a locally hosted Ollama model.
- Responses are generated using a locally hosted language model.
- No external LLM API key is required for the intended local Ollama workflow.

Your documents remain on your machine when using this local setup.

---

## Future Improvements

- Improve retrieval quality through additional ranking strategies.
- Expand automated evaluation and benchmarking.
- Optimize response generation latency.
- Support additional document formats and retrieval techniques.

---

## Author

**Spandana Pabolu**

[GitHub](https://github.com/Spandana1912)

