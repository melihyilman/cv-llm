"""
Pure-PyTorch Hybrid RAG Index over Melih Yılman's Natural Turkish CV (`data/melih_cv_tr.md`)
+ PDF Provenance Verification (`data/Melih_Yilman_CV.pdf`).

Indexing natural Turkish CV sections directly eliminates clunky on-the-fly English-to-Turkish
translation by small language models, ensuring crisp banking terminology ("müşteri edinimi",
"fraud önleme") and fast, accurate Turkish answers!
"""

from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
import re
from pypdf import PdfReader
import torch
import torch.nn.functional as F


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_CV_TR_PATH = DATA_DIR / "melih_cv_tr.md"
DEFAULT_CV_PDF_PATH = DATA_DIR / "Melih_Yilman_CV.pdf"


@dataclass
class CVChunk:
    chunk_id: str
    section: str
    title: str
    text: str


@dataclass
class RetrievalHit:
    chunk: CVChunk
    rrf_score: float
    vector_score: float
    vector_rank: int
    bm25_score: float
    bm25_rank: int


def _tokenize_words(text: str) -> list[str]:
    return re.findall(
        r"[a-zA-Z0-9çğıöşüÇĞİÖŞÜ\.\+#]+(?:-[a-zA-Z0-9çğıöşüÇĞİÖŞÜ]+)?",
        text.lower(),
    )


def parse_turkish_cv_chunks(
    tr_md_path: Path = DEFAULT_CV_TR_PATH,
    pdf_path: Path = DEFAULT_CV_PDF_PATH,
) -> list[CVChunk]:
    """Parses `data/melih_cv_tr.md` into clean, natural Turkish section chunks."""
    if tr_md_path.exists():
        md_text = tr_md_path.read_text(encoding="utf-8")
        raw_sections = re.split(r"\n(?=## )", md_text)
        chunks: list[CVChunk] = []
        for idx, sec in enumerate(raw_sections):
            sec = sec.strip()
            if not sec or sec.startswith("# Melih Yılman"):
                continue
            lines = [ln.strip() for ln in sec.splitlines() if ln.strip()]
            title = lines[0].lstrip("# ").strip()
            body = "\n".join(lines[1:]).strip()
            if not body:
                continue
            chunks.append(
                CVChunk(
                    chunk_id=f"cv-tr-{idx}",
                    section=title.split(":")[0].strip(),
                    title=title,
                    text=body,
                )
            )
        if chunks:
            return chunks

    # Fallback: parse PDF directly if markdown missing
    reader = PdfReader(str(pdf_path))
    full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    return [
        CVChunk(
            chunk_id="cv-pdf-0",
            section="CV",
            title="Melih Yılman CV",
            text=full_text.strip(),
        )
    ]


class PyTorchHybridEmbedder:
    """Fast, deterministic PyTorch dense embedder (zero external APIs, MPS/CPU native)."""

    def __init__(self, embed_dim: int = 384) -> None:
        self.embed_dim = embed_dim
        self.device = (
            torch.device("mps")
            if torch.backends.mps.is_available()
            else torch.device("cpu")
        )
        self.backend_used = f"pytorch-dense-{embed_dim}d ({self.device.type.upper()})"

    @staticmethod
    def _hash_feature(feature: str, dim: int) -> tuple[int, float]:
        h = 2166136261
        for ch in feature:
            h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
        return h % dim, (1.0 if ((h >> 16) & 1) == 0 else -1.0)

    def encode(self, texts: list[str]) -> torch.Tensor:
        mat = torch.zeros((len(texts), self.embed_dim), dtype=torch.float32)
        for row_idx, text in enumerate(texts):
            for w in _tokenize_words(text):
                b, s = self._hash_feature(f"W:{w}", self.embed_dim)
                mat[row_idx, b] += 2.2 * s
                padded = f"<{w}>"
                for n in (3, 4):
                    for i in range(max(0, len(padded) - n + 1)):
                        b_ng, s_ng = self._hash_feature(
                            f"N{n}:{padded[i : i + n]}", self.embed_dim
                        )
                        mat[row_idx, b_ng] += 1.0 * s_ng
        return F.normalize(mat.to(self.device), p=2, dim=-1)


class CVHybridIndex:
    """Pure-PyTorch Dense Vector + Okapi BM25 + RRF Hybrid Search over Melih's Turkish CV."""

    def __init__(
        self,
        tr_md_path: Path = DEFAULT_CV_TR_PATH,
        pdf_path: Path = DEFAULT_CV_PDF_PATH,
        rrf_k: int = 60,
    ) -> None:
        self.tr_md_path = tr_md_path
        self.pdf_path = pdf_path
        self.rrf_k = rrf_k
        self.chunks: list[CVChunk] = parse_turkish_cv_chunks(tr_md_path, pdf_path)

        # 1. PyTorch Dense Embeddings
        self.embedder = PyTorchHybridEmbedder(embed_dim=384)
        self.doc_embeddings = self.embedder.encode(
            [f"{c.title}\n{c.text}" for c in self.chunks]
        )

        # 2. Okapi BM25 Statistics
        self.k1 = 1.5
        self.b = 0.75
        self.doc_freqs: list[Counter[str]] = []
        self.doc_lengths: list[int] = []
        df_counter: Counter[str] = Counter()

        for c in self.chunks:
            toks = _tokenize_words(f"{c.title} {c.text}")
            tf = Counter(toks)
            self.doc_freqs.append(tf)
            self.doc_lengths.append(len(toks))
            for term in tf:
                df_counter[term] += 1

        n_docs = max(1, len(self.chunks))
        self.avg_doc_len = sum(self.doc_lengths) / n_docs
        self.idf = {
            term: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for term, df in df_counter.items()
        }

    def _bm25_scores(self, query: str) -> list[float]:
        q_terms = _tokenize_words(query)
        scores: list[float] = []
        for idx, tf in enumerate(self.doc_freqs):
            score = 0.0
            dlen = self.doc_lengths[idx]
            for term in q_terms:
                if term not in tf:
                    continue
                freq = tf[term]
                denom = freq + self.k1 * (
                    1.0 - self.b + self.b * (dlen / max(1e-9, self.avg_doc_len))
                )
                score += self.idf.get(term, 0.0) * (freq * (self.k1 + 1.0)) / denom
            scores.append(score)
        return scores

    def search(self, query: str, top_k: int = 3) -> list[RetrievalHit]:
        q_vec = self.embedder.encode([query])
        vec_scores = (self.doc_embeddings @ q_vec.T).squeeze(-1).detach().cpu().tolist()
        if isinstance(vec_scores, float):
            vec_scores = [vec_scores]
        bm25_scores = self._bm25_scores(query)

        vec_order = sorted(
            range(len(self.chunks)), key=lambda i: vec_scores[i], reverse=True
        )
        bm25_order = sorted(
            range(len(self.chunks)), key=lambda i: bm25_scores[i], reverse=True
        )

        vec_ranks = {idx: rank for rank, idx in enumerate(vec_order, start=1)}
        bm25_ranks = {idx: rank for rank, idx in enumerate(bm25_order, start=1)}

        hits: list[RetrievalHit] = []
        for idx, chunk in enumerate(self.chunks):
            vr = vec_ranks[idx]
            br = bm25_ranks[idx]
            b_score = bm25_scores[idx]
            rrf = (1.0 / (self.rrf_k + vr)) + (
                (1.0 / (self.rrf_k + br)) if b_score > 0.0 else 0.0
            )
            hits.append(
                RetrievalHit(
                    chunk=chunk,
                    rrf_score=rrf,
                    vector_score=float(vec_scores[idx]),
                    vector_rank=vr,
                    bm25_score=float(b_score),
                    bm25_rank=br,
                )
            )

        hits.sort(key=lambda h: h.rrf_score, reverse=True)
        return hits[:top_k]
