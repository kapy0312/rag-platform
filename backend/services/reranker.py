"""
Reranker 服務：對粗排（RRF 融合）撈回的候選片段做精排。
用 BAAI/bge-reranker-v2-m3，透過 FlagEmbedding 套件本機載入，
第一次執行時會自動從 HuggingFace Hub 下載權重到本機 cache。

跟 embedding.py／llm.py 不同，這支模組目前只有「本機」這條路徑——
rerank 直接吃執行這支 FastAPI process 所在那台機器的 GPU（有 CUDA 就用，
沒有就退回 CPU），不像 Ollama 是打網路請求給另一台機器的常駐服務。
雲端路徑（RAG_ENV=cloud）這次先不做。
"""
from typing import List, Optional

from FlagEmbedding import FlagReranker

_reranker: Optional[FlagReranker] = None


def _get_reranker() -> FlagReranker:
    """延遲載入，process 生命週期內只初始化一次"""
    global _reranker
    if _reranker is None:
        _reranker = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=True)
    return _reranker


def rerank(query: str, chunks: List[dict], top_k: int) -> List[dict]:
    """
    對候選 chunks 依「query 跟這段內容有多相關」重新排序，取前 top_k 筆。
    chunks 裡每個 dict 至少要有 "text" 欄位。
    """
    if not chunks:
        return []

    reranker = _get_reranker()
    pairs = [[query, c["text"]] for c in chunks]
    scores = reranker.compute_score(pairs, normalize=True)

    # compute_score 對單一 pair 會回傳 float 而不是 list，統一成 list 處理
    if isinstance(scores, float):
        scores = [scores]

    scored = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
    return [c for c, _ in scored[:top_k]]