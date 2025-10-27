from typing import List, Tuple, Dict
from glob import glob
import os, sys, uuid, time, json

# ---------- LLM for HyDE ----------
from langchain_openai import AzureChatOpenAI

# ---------- Documents ----------
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document as LCDocument
from langchain_text_splitters import SentenceTransformersTokenTextSplitter

# ---------- Embeddings ----------
from langchain_huggingface import HuggingFaceEmbeddings

# ---------- Vectorstores ----------
from langchain_community.vectorstores import Milvus, Chroma

# ---------- Sparse (BM25) ----------
from langchain_community.retrievers import BM25Retriever

from pymilvus import connections, utility  # keep this

# ---------- monoT5 reranker ----------
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# =========================
# Config
# =========================
# Azure OpenAI Setup
from dotenv import load_dotenv
# ---------- Load environment ----------
load_dotenv()
USE_MILVUS = True  # We’ll fall back if not available

AZURE_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_DEPLOYMENT_NAME = os.getenv("AZURE_DEPLOYMENT_NAME", "gpt-4o-mini")
AZURE_API_VERSION = os.getenv("AZURE_API_VERSION", "2025-01-01-preview")

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-large-en-v1.5")

# Milvus / Zilliz setup
ZILLIZ_URI = os.getenv("ZILLIZ_URI")
ZILLIZ_TOKEN = os.getenv("ZILLIZ_TOKEN")
MILVUS_HOST = os.getenv("MILVUS_HOST", "127.0.0.1")
MILVUS_PORT = int(os.getenv("MILVUS_PORT", 19530))

# Chunking
SMALL_CHUNK = 175
LARGE_CHUNK = 512
CHUNK_OVERLAP = 20

SAFE_META_KEYS = {"source", "page", "chunk_size", "chunk_id", "parent_id"}  # add parent_id

COLL_SMALL = "chem_rag_small_175"
CLEAN_INDEX = False  # True only when you want a full rebuild

# Retrieval knobs
BM25_K = 30          # slightly higher K to help recall for fusion
DENSE_K = 30         # dense pool before fusion
FUSION_K = 60        # RRF constant (kept for compatibility)
TOP_K_FINAL = 5      # what we return
RRF_K = 60           # reciprocal rank fusion parameter

# Reranker
MONOT5_MODEL_NAME = os.environ.get("MONOT5_MODEL", "castorini/monot5-base-msmarco")
MAX_DOC_CHARS_FOR_RERANK = 2500

# =========================
# Helpers
# =========================
def build_embedder():
    # bge-large-en works best with normalized embeddings
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        encode_kwargs={"normalize_embeddings": True}
    )

def sentence_token_splitter(tokens_per_chunk: int) -> SentenceTransformersTokenTextSplitter:
    # If the tokenizer name is ever an issue locally, change model_name="gpt2"
    return SentenceTransformersTokenTextSplitter(
        tokens_per_chunk=tokens_per_chunk,
        chunk_overlap=CHUNK_OVERLAP,
        model_name=EMBEDDING_MODEL_NAME
    )

def load_pdfs(paths: List[str]) -> List[LCDocument]:
    docs: List[LCDocument] = []
    for p in paths:
        try:
            loader = PyPDFLoader(p)
            docs.extend(loader.load())
        except Exception as e:
            print(f"⚠️ Skipping {p}: {e}")
    return docs

def apply_chunking(docs: List[LCDocument]) -> Tuple[List[LCDocument], List[LCDocument]]:
    """
    Small-to-big: build LARGE (512) first, then make SMALL (175) inside each LARGE.
    Each SMALL has metadata['parent_id'] set to its enclosing LARGE chunk_id.
    """
    splitter_large = sentence_token_splitter(LARGE_CHUNK)
    splitter_small = sentence_token_splitter(SMALL_CHUNK)

    # 1) make large windows
    large_chunks = splitter_large.split_documents(docs)

    # assign stable IDs + tidy metadata
    large_docs: List[LCDocument] = []
    for c in large_chunks:
        md = dict(c.metadata) if c.metadata else {}
        large_id = md.get("chunk_id") or f"L_{uuid.uuid4().hex[:10]}"
        md.update({
            "chunk_id": large_id,
            "chunk_size": LARGE_CHUNK,
            "source": md.get("source", ""),
            "page": md.get("page", -1),
        })
        large_docs.append(LCDocument(page_content=c.page_content, metadata=md))

    # 2) small windows inside each large (so we know the parent relationship)
    small_docs: List[LCDocument] = []
    for big in large_docs:
        # split *this* large window into smaller overlapping windows
        subs = splitter_small.split_documents([big])
        for s in subs:
            md = dict(s.metadata) if s.metadata else {}
            md.update({
                "chunk_id": md.get("chunk_id") or f"S_{uuid.uuid4().hex[:10]}",
                "parent_id": big.metadata["chunk_id"],   # link to large
                "chunk_size": SMALL_CHUNK,
                "source": big.metadata.get("source", ""),
                "page": big.metadata.get("page", -1),
            })
            small_docs.append(LCDocument(page_content=s.page_content, metadata=md))

    return small_docs, large_docs

def sanitize_docs(docs):
    cleaned = []
    for d in docs:
        md = d.metadata or {}
        md_clean = {k: md.get(k) for k in SAFE_META_KEYS if k in md}
        # ensure scalar types; stringify anything weird
        for k, v in list(md_clean.items()):
            if not isinstance(v, (str, int, float, bool)) and v is not None:
                md_clean[k] = str(v)
        cleaned.append(type(d)(page_content=d.page_content, metadata=md_clean))
    return cleaned

def connect_milvus_or_fallback(embedder, small_docs):
    ZILLIZ_URI = "https://in03-f3fdb1b338d5686.serverless.gcp-us-west1.cloud.zilliz.com"
    ZILLIZ_TOKEN = "46dff8c5c6f6d8eb428c36c6ac5da63c8c00f15d55350730f9c19d9e4b351fa0b63c3cf612d892f8454eef7b43ec7f6a80b3c54b"

    conn_args = {"uri": ZILLIZ_URI, "token": ZILLIZ_TOKEN}
    try:
        connections.connect(alias="default", **conn_args)

        if CLEAN_INDEX and utility.has_collection(COLL_SMALL):
            utility.drop_collection(COLL_SMALL)

        if utility.has_collection(COLL_SMALL):
            vs_small = Milvus(
                embedding_function=embedder,
                collection_name=COLL_SMALL,
                connection_args=conn_args,
                search_params={"metric_type": "IP"},
            )
        else:
            vs_small = Milvus.from_documents(
                small_docs,
                embedder,
                collection_name=COLL_SMALL,
                connection_args=conn_args,
                index_params={"index_type": "AUTOINDEX", "metric_type": "IP"},
                search_params={"metric_type": "IP"},
            )
        print("✅ Connected to Zilliz Cloud (small collection).")
        return vs_small, True

    except Exception as e:
        print(f"⚠️ Zilliz connection failed ({e}); falling back to Chroma…")
        chroma_dir = "./chroma_fallback_db"
        os.makedirs(chroma_dir, exist_ok=True)
        vs_small = Chroma.from_documents(
            small_docs, embedder, persist_directory=os.path.join(chroma_dir, "small")
        )
        print("✅ Using Chroma (fallback).")
        return vs_small, False

def build_parent_lookup(large_docs: List[LCDocument]) -> Dict[str, LCDocument]:
    # map large chunk_id -> large Document
    return {d.metadata["chunk_id"]: d for d in large_docs}

def make_bm25(docs_small: List[LCDocument]) -> BM25Retriever:
    bm25 = BM25Retriever.from_documents(docs_small)
    bm25.k = BM25_K
    return bm25

def hyde_llm() -> AzureChatOpenAI:
    return AzureChatOpenAI(
        openai_api_version=AZURE_API_VERSION,
        azure_deployment=AZURE_DEPLOYMENT_NAME,
        temperature=0.2,
        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        openai_api_key=os.environ["AZURE_OPENAI_API_KEY"],
    )

def generate_hyde(query: str, llm: AzureChatOpenAI) -> str:
    # Short and factual—keeps HyDE close to likely ground truth
    prompt = (
        "You are a senior chromatography/mass spec troubleshooting expert.\n"
        "Given a user question, write a concise hypothetical answer (3–6 sentences)\n"
        "covering: likely root cause, specific evidence/signs, and an actionable fix.\n"
        "Avoid hedging and keep terminology technical and precise.\n\n"
        f"Question: {query}\n\n"
        "Hypothetical answer:"
    )
    return llm.invoke(prompt).content.strip()

def reciprocal_rank_fusion(runs: Dict[str, Dict[str, float]], k: int = RRF_K) -> Dict[str, float]:
    """
    runs: dict of {run_name: {doc_id: rank_index (0-based) or score}}
    If values look like scores, we convert to ranks by descending sort.
    """
    fused: Dict[str, float] = {}
    for run_name, id2val in runs.items():
        # Convert to ranks (0-based) by sorting descending value
        items = sorted(id2val.items(), key=lambda kv: kv[1], reverse=True)
        for rank, (doc_id, _) in enumerate(items):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank + 1.0)
    return fused

def docs_to_rankmap(docs: List[LCDocument], id_key: str = "chunk_id") -> Dict[str, float]:
    # We just use rank position as value for RRF
    out: Dict[str, float] = {}
    for i, d in enumerate(docs):
        out[d.metadata.get(id_key, f"noid_{i}")] = float(len(docs) - i)  # higher is better
    return out

def dedup_preserve_order(docs: List[LCDocument], key: str = "chunk_id") -> List[LCDocument]:
    seen = set()
    out = []
    for d in docs:
        k = d.metadata.get(key)
        if k in seen:
            continue
        seen.add(k)
        out.append(d)
    return out

def _dense_topk(vs, text: str, k: int):
    return vs.similarity_search(text, k=k)  # rank-only (works Milvus/Chroma)

# ---------- monoT5 Reranker ----------
class MonoT5Reranker:
    def __init__(self, model_name: str = MONOT5_MODEL_NAME):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.model.eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    @torch.no_grad()
    def score(self, query: str, doc_text: str, max_doc_chars: int = MAX_DOC_CHARS_FOR_RERANK) -> float:
        # Truncate long docs to keep inference fast/stable
        doc_text = (doc_text or "")[:max_doc_chars]
        prompt = f"Query: {query} Document: {doc_text}\nRelevant:"
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True).to(self.device)
        labels = self.tokenizer(" true", return_tensors="pt").input_ids.to(self.device)
        outputs = self.model(**inputs, labels=labels)
        # Negative loss → higher is better (approx relevance log-prob)
        return -float(outputs.loss.detach().cpu().item())

    def rerank(self, query: str, docs: List[LCDocument], top_n: int = TOP_K_FINAL) -> List[Tuple[LCDocument, float]]:
        scored = [(d, self.score(query, d.page_content)) for d in docs]
        scored.sort(key=lambda t: t[1], reverse=True)
        return scored[:top_n]

# =========================
# Retrieval pipeline (to the retrieval point)
# =========================
def hybrid_retrieve_with_monoT5(
    query: str,
    bm25: BM25Retriever,           # built over SMALL docs
    vs_small,                      # vector store over SMALL docs
    large_lookup: Dict[str, LCDocument],  # from build_parent_lookup
    hyde_model: AzureChatOpenAI,
    dense_k: int = DENSE_K,
    top_k_final: int = TOP_K_FINAL,
    use_reranker: bool = True,
    monot5_model_name: str = MONOT5_MODEL_NAME,
) -> List[LCDocument]:

    # 1) HyDE → dense on SMALL
    hyde_doc = generate_hyde(query, hyde_model)
    dense_small = _dense_topk(vs_small, hyde_doc, dense_k)

    # 2) BM25 on SMALL
    try:
        sparse_small = bm25.invoke(query)
    except AttributeError:
        sparse_small = bm25.get_relevant_documents(query)

    # 3) Fuse SMALL results (RRF) by rank
    runs = {
        "dense_small": docs_to_rankmap(dense_small),
        "bm25_small":  docs_to_rankmap(sparse_small),
    }
    fused = reciprocal_rank_fusion(runs, k=RRF_K)

    # 4) Map SMALL → parent LARGE, dedupe by parent_id (return a candidate set)
    seen_parents = set()
    large_candidates: List[LCDocument] = []

    # order small docs by fused score
    small_by_rank = sorted(
        ((d, fused.get(d.metadata.get("chunk_id", ""), 0.0)) for d in (dense_small + sparse_small)),
        key=lambda t: t[1],
        reverse=True
    )

    for d, _score in small_by_rank:
        pid = d.metadata.get("parent_id")
        if pid and pid not in seen_parents and pid in large_lookup:
            large_candidates.append(large_lookup[pid])
            seen_parents.add(pid)
        if len(large_candidates) >= max(top_k_final * 3, 20):
            # keep a reasonable pool for reranking
            break

    # Fallback: if we have too few candidates, keep filling
    if len(large_candidates) < top_k_final:
        for d, _score in small_by_rank:
            pid = d.metadata.get("parent_id")
            if pid and pid not in seen_parents and pid in large_lookup:
                large_candidates.append(large_lookup[pid])
                seen_parents.add(pid)
                if len(large_candidates) >= top_k_final:
                    break

    if not use_reranker:
        return large_candidates[:top_k_final]

    # 5) monoT5 rerank on LARGE candidates → top-k
    reranker = MonoT5Reranker(monot5_model_name)
    topk = reranker.rerank(query, large_candidates, top_n=top_k_final)
    return [d for (d, _score) in topk]

# =========================
# Entrypoint
# =========================
def main():
    base_dir = "Documents"
    pdf_files = glob(os.path.join(base_dir, "*.pdf")) + glob(os.path.join(base_dir, "bruker", "*.pdf"))
    if not pdf_files:
        sys.exit("⚠️  No PDFs found in Documents/ or Documents/bruker/")

    print("Loading PDFs…")
    raw_docs = load_pdfs(pdf_files)

    print("Chunking (175 / 512 with 20 overlap)…")
    small_docs, large_docs = apply_chunking(raw_docs)
    small_docs = sanitize_docs(small_docs)
    large_docs = sanitize_docs(large_docs)

    print("Building embedder & vectorstore (SMALL only)…")
    embedder = build_embedder()
    vs_small, _using_milvus = connect_milvus_or_fallback(embedder, small_docs)

    print("Creating BM25 retriever over SMALL chunks…")
    bm25 = make_bm25(small_docs)

    large_lookup = build_parent_lookup(large_docs)

    if len(sys.argv) < 2:
        sys.exit('⚠️  Usage: python app_final_monoT5.py "your question here"')

    query = sys.argv[1]
    llm = hyde_llm()

    print("Running HyDE + Hybrid on SMALL, mapping to LARGE, monoT5 rerank → top-5…")
    t0 = time.time()
    results = hybrid_retrieve_with_monoT5(
        query, bm25, vs_small, large_lookup, llm,
        dense_k=DENSE_K, top_k_final=TOP_K_FINAL,
        use_reranker=True, monot5_model_name=MONOT5_MODEL_NAME
    )
    dt = time.time() - t0
    print(f"Done in {dt:.2f}s.\n")

    for i, d in enumerate(results, 1):
        src = d.metadata.get("source", "??")
        page = d.metadata.get("page", "??")
        csz = d.metadata.get("chunk_size", "??")
        print(f"\n=== RESULT {i} | source={src} | page={page} | chunk={csz} ===")
        print(d.page_content[:1000])

if __name__ == "__main__":
    main()
