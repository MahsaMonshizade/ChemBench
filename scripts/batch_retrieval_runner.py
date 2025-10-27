# run_app_monoT5.py
import os
import sys
import time
import pandas as pd
from glob import glob

# Make sibling imports work (expects your monoT5-augmented script in same folder)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from dotenv import load_dotenv

# Load environment variables (.env file)
load_dotenv()

# >>> CHANGE THIS if your file is named differently (e.g., app_final_monoT5.py)
from retrieval_hybrid_monoT5 import (
    load_pdfs,
    apply_chunking,
    sanitize_docs,
    build_parent_lookup,
    make_bm25,
    hyde_llm,
    build_embedder,
    connect_milvus_or_fallback,
    hybrid_retrieve_with_monoT5,
    TOP_K_FINAL,
    DENSE_K,
)

def main():
    # -------- Paths / I/O --------
    # Usage: python run_app_monoT5.py [input_csv] [output_csv] [base_dir]
    input_csv = sys.argv[1] if len(sys.argv) > 1 else "Dataset/expert_filtered_lcms_eval_dataset.csv"
    output_csv = sys.argv[2] if len(sys.argv) > 2 else "chembench_Results/rag_bp_retrieval.csv"
    base_dir  = sys.argv[3] if len(sys.argv) > 3 else "Documents"

    os.makedirs(os.path.dirname(output_csv), exist_ok=True) if os.path.dirname(output_csv) else None

    # -------- PDFs -> chunks (small-to-big) --------
    pdf_files = (
        glob(os.path.join(base_dir, "*.pdf"))
        + glob(os.path.join(base_dir, "bruker", "*.pdf"))
    )
    if not pdf_files:
        sys.exit("⚠️ No PDFs found in Documents/ or Documents/bruker/")

    print(f"Found {len(pdf_files)} PDFs. Loading…")
    raw_docs = load_pdfs(pdf_files)

    print("Chunking (175 / 512 with 20 overlap)…")
    small_docs, large_docs = apply_chunking(raw_docs)
    small_docs = sanitize_docs(small_docs)
    large_docs = sanitize_docs(large_docs)
    large_lookup = build_parent_lookup(large_docs)

    # -------- Vector store + BM25 --------
    print("Building embedder & vector index for SMALL chunks…")
    embedder = build_embedder()
    vs_small, using_milvus = connect_milvus_or_fallback(embedder, small_docs)
    print(f"Vector store: {'Milvus/Zilliz' if using_milvus else 'Chroma (fallback)'}")

    print("Creating BM25 retriever over SMALL chunks…")
    bm25 = make_bm25(small_docs)

    # -------- HyDE LLM --------
    llm = hyde_llm()

    # -------- Load questions --------
    if not os.path.exists(input_csv):
        sys.exit(f"⚠️ Input CSV not found: {input_csv}")

    df = pd.read_csv(input_csv)

    # Ensure required columns exist (keep extras if present)
    required_cols = ["context", "question", "answer", "source", "page"]
    for col in required_cols:
        if col not in df.columns:
            print(f"⚠️ Missing column '{col}' in input; creating empty fallback.")
            df[col] = ""

    # Prepare output columns for top-K LARGE chunks
    for rank in range(1, TOP_K_FINAL + 1):
        pfx = f"chunk_{rank}"
        for suffix in ["content", "source", "page", "large_id"]:
            col = f"{pfx}_{suffix}"
            if col not in df.columns:
                df[col] = ""

    # -------- Run retrieval per row --------
    print(f"Running retrieval across dataset ({len(df)} rows)…")
    t_start = time.time()
    checkpoint_every = int(os.environ.get("CHECKPOINT_EVERY", "10"))

    for i, row in df.iterrows():
        query = str(row.get("question", "")).strip()
        if not query:
            print(f"[{i+1}/{len(df)}] (empty question) — skipping")
            continue

        print(f"[{i+1}/{len(df)}] {query[:80]!r}")
        try:
            top_big = hybrid_retrieve_with_monoT5(
                query=query,
                bm25=bm25,
                vs_small=vs_small,
                large_lookup=large_lookup,
                hyde_model=llm,
                dense_k=DENSE_K,
                top_k_final=TOP_K_FINAL,
                use_reranker=True,  # monoT5 enabled
            )
        except Exception as e:
            print(f"   ⚠️ Retrieval failed on row {i} ({e}); writing blanks.")
            top_big = []

        # Write top-K LARGE blocks
        for rank in range(TOP_K_FINAL):
            pfx = f"chunk_{rank+1}"
            if rank < len(top_big):
                doc = top_big[rank]
                df.at[i, f"{pfx}_content"]  = doc.page_content
                df.at[i, f"{pfx}_source"]   = doc.metadata.get("source", "")
                df.at[i, f"{pfx}_page"]     = doc.metadata.get("page", "")
                df.at[i, f"{pfx}_large_id"] = doc.metadata.get("chunk_id", "")
            else:
                df.at[i, f"{pfx}_content"]  = ""
                df.at[i, f"{pfx}_source"]   = ""
                df.at[i, f"{pfx}_page"]     = ""
                df.at[i, f"{pfx}_large_id"] = ""

        # Optional: save every N rows to avoid losing progress
        if checkpoint_every > 0 and (i + 1) % checkpoint_every == 0:
            df.to_csv(output_csv, index=False)
            print(f"   💾 Checkpoint saved → {output_csv}")

    # -------- Save final --------
    df.to_csv(output_csv, index=False)
    print(f"Done in {time.time() - t_start:.1f}s. Wrote {output_csv}")

if __name__ == "__main__":
    main()
