#!/usr/bin/env python3
# gen_from_repacked_bp_nocite.py
# Usage: python gen_from_repacked_bp_nocite.py
#
# Input:  chembench_Results/rag_bp_retrieval.csv
# Output: chembench_Results/experts_rag_bp_generated_new.csv
#
# Produces: generated_answer, gen_latency_seconds

import os
import time
import re
import pandas as pd
from typing import List, Dict
from langchain_openai import AzureChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv
load_dotenv()

# =========================
# Azure / Model Config
# =========================
# (ENV wins; fallback values are for convenience only.)
AZURE_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_DEPLOYMENT_NAME = os.getenv("AZURE_DEPLOYMENT_NAME", "gpt-4o-mini")
AZURE_API_VERSION = os.getenv("AZURE_API_VERSION", "2025-01-01-preview")

# =========================
# I/O (hard-coded)
# =========================
INPUT_CSV  = "chembench_Results/rag_bp_retrieval.csv"
OUTPUT_CSV = "chembench_Results/rag_bp_generated.csv"

# =========================
# Prompt & Packing Controls
# =========================
TOP_K = 5                    # expects chunk_1_* ... chunk_5_*
MAX_CHARS_PER_CHUNK = 1600
MAX_TOTAL_CONTEXT_CHARS = 7000
ANSWER_TARGET_TOKENS = 512   # Chat Completions param = max_tokens
MAX_CONTINUATIONS = 3        # if cut off by length, continue up to this many times
PRINT_CONTEXT = False        # set True to debug the packed context

# =========================
# Utilities
# =========================
def _strip(s: str) -> str:
    return (s or "").strip()

def _shorten(text: str, max_chars: int) -> str:
    t = (text or "")
    if len(t) <= max_chars:
        return t
    cut = t[:max_chars]
    m = re.search(r'(?s)^.*?(?:[\.\?\!]\s|\n)\Z', cut)
    return m.group(0).strip() if m else cut.strip()

def _collect_chunks(row) -> List[Dict]:
    chunks = []
    for i in range(1, TOP_K + 1):
        content = _strip(row.get(f"chunk_{i}_content", ""))
        if not content:
            continue
        chunks.append({
            "rank": i,
            "content": _shorten(content, MAX_CHARS_PER_CHUNK),
            "source": _strip(row.get(f"chunk_{i}_source", "")),
            "page": str(row.get(f"chunk_{i}_page", "")),
            "large_id": _strip(row.get(f"chunk_{i}_large_id", "")),
        })
    return chunks

def _repack_chunks_for_prompt(chunks: List[Dict]) -> str:
    """Build one context string with per-chunk headers, capped by MAX_TOTAL_CONTEXT_CHARS."""
    out_parts, total = [], 0
    for ch in chunks:
        header = f"[Chunk {ch['rank']}] Source={ch['source']} | Page={ch['page']} | ID={ch['large_id']}"
        body = ch["content"]
        block = header + "\n" + body
        if total + len(block) > MAX_TOTAL_CONTEXT_CHARS and out_parts:
            break
        out_parts.append(block)
        total += len(block)
    return "\n\n-----\n\n".join(out_parts)

def _build_system_prompt() -> str:
    return (
        "You are a senior LC–MS/HPLC troubleshooting specialist.\n"
        "Answer the question strictly using the provided context chunks.\n"
        "Be direct, detailed, and instructional. Use exact UI paths, button names, "
        "and parameter values as shown.\n"
        "If the context lacks the answer, state you cannot answer from the provided documents.\n"
        "Avoid speculation."
    )

def _build_user_prompt(question: str, context: str) -> str:
    return (
        f"Question:\n{question}\n\n"
        f"Context (authoritative; only use this):\n{context}\n\n"
        "Instructions:\n"
        "- If answerable strictly from the context, provide a complete, step-by-step solution.\n"
        "- Prefer the procedure that matches the question scope.\n"
        "- Summarize precisely; no giant quotes.\n"
        "- Do NOT include citations or reference numbers.\n"
        "- If the context is insufficient, say so clearly."
    )

# =========================
# LLM Wrapper
# =========================
def _azure_llm() -> AzureChatOpenAI:
    # NOTE: Use Chat Completions param name 'max_tokens' (not 'max_output_tokens').
    return AzureChatOpenAI(
        openai_api_version=AZURE_API_VERSION,
        azure_deployment=AZURE_DEPLOYMENT_NAME,
        temperature=0.2,
        max_tokens=ANSWER_TARGET_TOKENS,
        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        openai_api_key=os.environ["AZURE_OPENAI_API_KEY"],
        timeout=120,
    )

def _answer_with_llm(llm: AzureChatOpenAI, question: str, chunks: List[Dict]) -> str:
    if not chunks:
        return "I cannot answer this question from the provided documents."

    repacked = _repack_chunks_for_prompt(chunks)
    if PRINT_CONTEXT:
        print("\n==== PACKED CONTEXT START ====\n")
        print(repacked[:2000] + ("\n... [truncated]" if len(repacked) > 2000 else ""))
        print("\n==== PACKED CONTEXT END ====\n")

    messages = [
        SystemMessage(content=_build_system_prompt()),
        HumanMessage(content=_build_user_prompt(question, repacked)),
    ]

    full_text = ""
    for _ in range(1 + MAX_CONTINUATIONS):
        resp = llm.invoke(messages)
        text = (resp.content or "").strip()
        if full_text and text:
            # avoid duplicate repeats when continuing
            if text.startswith(full_text[-200:]):
                text = text[len(full_text[-200:]):].lstrip()
        full_text += ("\n" if full_text and text and not full_text.endswith("\n") else "") + text

        # Detect truncation using finish_reason metadata if available
        finish = None
        try:
            md = getattr(resp, "response_metadata", {}) or {}
            finish = md.get("finish_reason") or (md.get("finish_reasons") or [None])[0]
        except Exception:
            pass

        if finish != "length":
            break  # not cut off

        # Ask model to continue exactly where it left off
        messages.append(resp)  # keep history
        messages.append(HumanMessage(content="Continue exactly from where you stopped. Do not repeat previous text."))

    return full_text.strip() if full_text.strip() else "I cannot answer this question from the provided documents."

# =========================
# Main
# =========================
def main():
    if not os.path.exists(INPUT_CSV):
        raise SystemExit(f"⚠️ Input CSV not found: {INPUT_CSV}")

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    df = pd.read_csv(INPUT_CSV)

    # Ensure output columns exist (no citations column anymore)
    for col in ["generated_answer", "gen_latency_seconds"]:
        if col not in df.columns:
            df[col] = ""

    llm = _azure_llm()
    t0_all = time.time()

    for i, row in df.iterrows():
        q = _strip(row.get("question", ""))
        if not q:
            df.at[i, "generated_answer"] = "No question provided."
            df.at[i, "gen_latency_seconds"] = 0.0
            continue

        chunks = _collect_chunks(row)

        t0 = time.time()
        try:
            answer = _answer_with_llm(llm, q, chunks)
        except Exception as e:
            answer = f"Error while generating answer: {e}"
        dt = time.time() - t0

        df.at[i, "generated_answer"] = answer
        df.at[i, "gen_latency_seconds"] = round(dt, 3)

        if (i + 1) % 10 == 0:
            print(f"   [{i+1}/{len(df)}] checkpoint saved…")
            df.to_csv(OUTPUT_CSV, index=False)

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"✅ Done in {time.time() - t0_all:.1f}s → {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
