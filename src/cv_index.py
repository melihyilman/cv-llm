"""
Pure-PyTorch Hybrid RAG index over Melih Yılman's Turkish CV (`data/melih_cv_tr.md`)
with PDF fallback (`data/Melih_Yilman_CV.pdf`).

Combines:
- L2-normalized word + character n-gram dense vectors (handles Turkish agglutinative morphology)
- Okapi BM25 lexical scoring
- Reciprocal Rank Fusion (RRF)
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any
from pypdf import PdfReader
import torch
import torch.nn.functional as F

from src.config import PATHS, RetrievalConfig, get_compute_device


DATA_DIR = PATHS.data_dir
DEFAULT_CV_TR_PATH = PATHS.cv_markdown
DEFAULT_CV_PDF_PATH = PATHS.cv_pdf

_TOKEN_PATTERN = re.compile(
    r"[a-zA-Z0-9çğıöşüÇĞİÖŞÜ\.\+#]+(?:-[a-zA-Z0-9çğıöşüÇĞİÖŞÜ]+)?"
)
_SECTION_SPLIT_PATTERN = re.compile(r"\n(?=## )")
_FNV_OFFSET_BASIS = 2166136261
_FNV_PRIME = 16777619


@dataclass(frozen=True)
class CVChunk:
    chunk_id: str
    section: str
    title: str
    text: str

    def to_dict(self) -> dict[str, str]:
        return {
            "chunk_id": self.chunk_id,
            "section": self.section,
            "title": self.title,
            "text": self.text,
        }


@dataclass(frozen=True)
class RetrievalHit:
    chunk: CVChunk
    rrf_score: float
    vector_score: float
    vector_rank: int
    bm25_score: float
    bm25_rank: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "title": self.chunk.title,
            "section": self.chunk.section,
            "text": self.chunk.text,
            "rrf_score": round(self.rrf_score, 4),
            "vector_score": round(self.vector_score, 3),
            "vector_rank": self.vector_rank,
            "bm25_score": round(self.bm25_score, 2),
            "bm25_rank": self.bm25_rank,
        }


def tokenize_words(text: str) -> list[str]:
    return _TOKEN_PATTERN.findall(text.lower())


def parse_turkish_cv_chunks(
    tr_md_path: Path = DEFAULT_CV_TR_PATH,
    pdf_path: Path = DEFAULT_CV_PDF_PATH,
) -> list[CVChunk]:
    """Parses markdown CV headings into chunks, falling back to PDF extraction if absent."""
    if tr_md_path.exists():
        md_text = tr_md_path.read_text(encoding="utf-8")
        chunks: list[CVChunk] = []
        for idx, raw_section in enumerate(_SECTION_SPLIT_PATTERN.split(md_text)):
            section_text = raw_section.strip()
            if not section_text or section_text.startswith("# Melih Yılman"):
                continue
            lines = [line.strip() for line in section_text.splitlines() if line.strip()]
            if len(lines) < 2:
                continue
            title = lines[0].lstrip("# ").strip()
            body = "\n".join(lines[1:]).strip()
            if not body:
                continue
            chunks.append(
                CVChunk(
                    chunk_id=f"cv-tr-{idx}",
                    section=title.split(":", 1)[0].strip(),
                    title=title,
                    text=body,
                )
            )
        if chunks:
            return chunks

    reader = PdfReader(str(pdf_path))
    full_text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    return [
        CVChunk(
            chunk_id="cv-pdf-0",
            section="CV",
            title="Melih Yılman CV",
            text=full_text,
        )
    ]


class PyTorchHybridEmbedder:
    """Deterministic PyTorch feature-hashed dense embedder (word + character n-grams)."""

    def __init__(self, config: RetrievalConfig | None = None, embed_dim: int | None = None) -> None:
        cfg = config or RetrievalConfig()
        self.embed_dim = embed_dim or cfg.embed_dim
        self.word_weight = cfg.word_weight
        self.ngram_weight = cfg.ngram_weight
        self.ngram_sizes = cfg.ngram_sizes
        # Keep CUDA uninitialized at import time so Hugging Face ZeroGPU stays safe.
        self.device = get_compute_device(allow_cuda=False)
        self.backend_used = f"pytorch-dense-{self.embed_dim}d ({self.device.type.upper()})"

    @staticmethod
    def _hash_feature(feature: str, dim: int) -> tuple[int, float]:
        h = _FNV_OFFSET_BASIS
        for ch in feature:
            h = ((h ^ ord(ch)) * _FNV_PRIME) & 0xFFFFFFFF
        sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
        return h % dim, sign

    def encode(self, texts: list[str]) -> torch.Tensor:
        matrix = torch.zeros((len(texts), self.embed_dim), dtype=torch.float32)
        for row_idx, text in enumerate(texts):
            for word in tokenize_words(text):
                bucket, sign = self._hash_feature(f"W:{word}", self.embed_dim)
                matrix[row_idx, bucket] += self.word_weight * sign
                padded = f"<{word}>"
                for n in self.ngram_sizes:
                    for start in range(max(0, len(padded) - n + 1)):
                        b_ng, s_ng = self._hash_feature(
                            f"N{n}:{padded[start : start + n]}", self.embed_dim
                        )
                        matrix[row_idx, b_ng] += self.ngram_weight * s_ng
        return F.normalize(matrix.to(self.device), p=2, dim=-1)


class OkapiBM25Index:
    """Lightweight Okapi BM25 scorer over pre-tokenized document chunks."""

    def __init__(
        self,
        documents: list[str],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self._doc_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        df_counter: Counter[str] = Counter()

        for doc in documents:
            tokens = tokenize_words(doc)
            tf = Counter(tokens)
            self._doc_freqs.append(tf)
            self._doc_lengths.append(len(tokens))
            for term in tf:
                df_counter[term] += 1

        n_docs = max(1, len(documents))
        self._avg_doc_len = sum(self._doc_lengths) / n_docs
        self._idf = {
            term: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for term, df in df_counter.items()
        }

    def score(self, query: str) -> list[float]:
        query_terms = tokenize_words(query)
        scores: list[float] = []
        avg_len = max(1e-9, self._avg_doc_len)

        for doc_len, tf in zip(self._doc_lengths, self._doc_freqs):
            score = 0.0
            norm = self.k1 * (1.0 - self.b + self.b * (doc_len / avg_len))
            for term in query_terms:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                score += self._idf.get(term, 0.0) * (freq * (self.k1 + 1.0)) / (freq + norm)
            scores.append(score)
        return scores


class CVHybridIndex:
    """Hybrid Dense + Okapi BM25 + RRF search index over Melih Yılman's CV."""

    def __init__(
        self,
        tr_md_path: Path = DEFAULT_CV_TR_PATH,
        pdf_path: Path = DEFAULT_CV_PDF_PATH,
        config: RetrievalConfig | None = None,
        rrf_k: int | None = None,
    ) -> None:
        self.config = config or RetrievalConfig()
        self.tr_md_path = tr_md_path
        self.pdf_path = pdf_path
        self.rrf_k = rrf_k if rrf_k is not None else self.config.rrf_k
        self.chunks: list[CVChunk] = parse_turkish_cv_chunks(tr_md_path, pdf_path)

        corpus_texts = [f"{chunk.title}\n{chunk.text}" for chunk in self.chunks]
        self.embedder = PyTorchHybridEmbedder(config=self.config)
        self.doc_embeddings = self.embedder.encode(corpus_texts)
        self._bm25 = OkapiBM25Index(
            documents=corpus_texts,
            k1=self.config.bm25_k1,
            b=self.config.bm25_b,
        )

    def get_profile_chunk(self) -> CVChunk | None:
        return next((chunk for chunk in self.chunks if "Özet" in chunk.title), None)

    def search(self, query: str, top_k: int = 3) -> list[RetrievalHit]:
        if not self.chunks or top_k <= 0:
            return []

        q_vec = self.embedder.encode([query])
        raw_vec_scores = (self.doc_embeddings @ q_vec.T).squeeze(-1).detach().cpu().tolist()
        vec_scores: list[float] = (
            [float(raw_vec_scores)]
            if isinstance(raw_vec_scores, (int, float))
            else [float(s) for s in raw_vec_scores]
        )
        bm25_scores = self._bm25.score(query)

        vec_ranks = self._rank_indices(vec_scores)
        bm25_ranks = self._rank_indices(bm25_scores)

        hits: list[RetrievalHit] = []
        for idx, chunk in enumerate(self.chunks):
            vec_rank = vec_ranks[idx]
            bm25_rank = bm25_ranks[idx]
            bm25_score = bm25_scores[idx]
            rrf_score = (1.0 / (self.rrf_k + vec_rank)) + (
                (1.0 / (self.rrf_k + bm25_rank)) if bm25_score > 0.0 else 0.0
            )
            hits.append(
                RetrievalHit(
                    chunk=chunk,
                    rrf_score=rrf_score,
                    vector_score=vec_scores[idx],
                    vector_rank=vec_rank,
                    bm25_score=bm25_score,
                    bm25_rank=bm25_rank,
                )
            )

        hits.sort(key=lambda hit: hit.rrf_score, reverse=True)
        return hits[:top_k]

    @staticmethod
    def _rank_indices(scores: list[float]) -> dict[int, int]:
        ordered = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)
        return {idx: rank for rank, idx in enumerate(ordered, start=1)}
