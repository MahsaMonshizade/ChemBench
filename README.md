# ChemBench

This repository implements a **Hybrid Retrieval-Augmented Generation (RAG)** system for technical troubleshooting (e.g., LC–MS / chromatography).  
It combines **BM25 + Dense Embeddings + HyDE + monoT5 reranking**, and optionally uses **Azure OpenAI (`gpt-4o-mini`)** to generate precise, concise answers.

## Environment Setup

To replicate this environment:

1. **Create a virtual environment**
   ```bash
   python3 -m venv env

   source env/bin/activate

   pip install -r requirements.txt
   ```

2. **Set environment variables**

  Create a file named .env in the project root (never commit it):

   ```bash
   # Azure OpenAI
   AZURE_OPENAI_API_KEY=your_api_key_here
   AZURE_OPENAI_ENDPOINT=https://your-endpoint.openai.azure.com/
   AZURE_DEPLOYMENT_NAME=gpt-4o-mini
   AZURE_API_VERSION=2025-01-01-preview

   # Optional: Milvus / Zilliz
   ZILLIZ_URI=https://your-zilliz-endpoint
   ZILLIZ_TOKEN=your_zilliz_token
   MILVUS_HOST=127.0.0.1
   MILVUS_PORT=19530

   ```
Then add .env to your .gitignore:
```bash
.env
```


   

   If Milvus or Zilliz Cloud is unavailable, the pipeline automatically falls back to a local Chroma vector store.



## Usage
1️⃣ Single-Query Retrieval
Run the hybrid retriever on a single question:

```bash
python build_hybrid_retriever.py "Why is my LC peak tailing?"
```


This script:

Loads PDFs from Documents/

Splits them into overlapping chunks (175 and 512 tokens)

Builds embeddings + BM25 index

Runs HyDE (Hypothetical Document Embeddings)

Fuses dense + sparse results

Applies monoT5 reranking to return the top-5 most relevant passages


2️⃣ Batch Retrieval (Dataset-Level)

Run retrieval for all questions in a dataset:

```bash
python run_batch_retrieval.py 
```

Dataset/expert_filtered_lcms_eval_dataset.csv 

chembench_Results/rag_bp_retrieval.csv


This produces an output CSV with columns such as:
chunk_1_content, chunk_1_source, chunk_1_page, chunk_1_large_id
up to chunk_5_* depending on your configured TOP_K_FINAL

3️⃣ LLM Answer Generation
Once retrieval is complete, generate concise answers:

```bash
python generation_from_retrieval.py
```


By default:

Input: chembench_Results/rag_bp_retrieval.csv

Output: chembench_Results/rag_bp_generated.csv


Pipeline Overview

PDFs → Chunking → Dense + BM25 → HyDE → Reciprocal Rank Fusion → monoT5 Rerank → Top-k Chunks → Answers

Outputs
File	Description
rag_bp_retrieval.csv	Retrieved top-k context chunks
rag_bp_generated.csv	generated concise answers
chroma_fallback_db/	Local vector DB fallback if Milvus is not used
