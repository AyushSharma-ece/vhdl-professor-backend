"""Google Drive Service Account sync and memory-mapped FAISS RAG engine (Render 512MB optimized)."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any

import faiss
from google import genai
from google.genai import types
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
import numpy as np

logger = logging.getLogger(__name__)

import re

DRIVE_READONLY_SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
VECTOR_DB_FILENAMES = ("vhdl_kb.faiss", "vhdl_metadata.db", "vector_db_config.json")
DEFAULT_EMBED_MODEL = "gemini-embedding-001"
DEFAULT_EMBED_DIM = 768
FTS_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "what", "when",
        "where", "which", "how", "why", "who", "are", "was", "were", "can",
        "could", "should", "would", "into", "about", "explain", "show",
        "write", "give", "make", "between", "using", "does", "not", "you",
    }
)


@dataclass(frozen=True)
class CitationChunk:
    """Single retrieved passage from the VHDL books/web/code knowledge base."""

    chunk_id: int
    score: float
    source_type: str
    source_title: str
    url_or_file: str
    page_or_section: str
    difficulty: str
    topic: str
    text: str


def load_drive_credentials() -> service_account.Credentials | None:
    """Load GCP Service Account credentials from env JSON, base64 JSON, or file path."""
    raw = os.environ.get("GOOGLE_SERVICE_ACCOUNT_JSON", "").strip()
    if raw:
        try:
            info = json.loads(raw)
        except json.JSONDecodeError:
            decoded = base64.b64decode(raw).decode("utf-8")
            info = json.loads(decoded)
        return service_account.Credentials.from_service_account_info(
            info, scopes=DRIVE_READONLY_SCOPES
        )

    cred_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    if cred_path and Path(cred_path).exists():
        return service_account.Credentials.from_service_account_file(
            cred_path, scopes=DRIVE_READONLY_SCOPES
        )
    return None


def sync_vector_db_from_drive(
    folder_id: str,
    local_dir: Path,
    force: bool = False,
) -> dict[str, Any]:
    """Stream FAISS index, SQLite metadata DB, and config from Google Drive using small 4MB chunks."""
    local_dir.mkdir(parents=True, exist_ok=True)
    creds = load_drive_credentials()
    if creds is None:
        return {
            "synced": False,
            "reason": "Missing GOOGLE_SERVICE_ACCOUNT_JSON or GOOGLE_APPLICATION_CREDENTIALS",
        }
    if not folder_id:
        return {"synced": False, "reason": "Missing GDRIVE_VECTOR_DB_FOLDER_ID"}

    service = build("drive", "v3", credentials=creds, cache_discovery=False)
    query = f"'{folder_id}' in parents and trashed = false"
    resp = (
        service.files()
        .list(
            q=query,
            fields="files(id, name, size, modifiedTime, md5Checksum)",
            pageSize=50,
            supportsAllDrives=True,
            includeItemsFromAllDrives=True,
        )
        .execute()
    )
    remote_files = {f["name"]: f for f in resp.get("files", [])}

    sync_state_path = local_dir / "sync_state.json"
    prev_state = (
        json.loads(sync_state_path.read_text(encoding="utf-8"))
        if sync_state_path.exists()
        else {}
    )

    downloaded: list[str] = []
    skipped: list[str] = []
    missing: list[str] = []

    for fname in VECTOR_DB_FILENAMES:
        fmeta = remote_files.get(fname)
        if not fmeta:
            missing.append(fname)
            continue

        dest = local_dir / fname
        tmp_dest = local_dir / f".{fname}.part"
        prev = prev_state.get(fname, {})
        unchanged = (
            not force
            and dest.exists()
            and prev.get("md5Checksum") == fmeta.get("md5Checksum")
            and prev.get("modifiedTime") == fmeta.get("modifiedTime")
        )
        if unchanged:
            skipped.append(fname)
            continue

        request = service.files().get_media(fileId=fmeta["id"], supportsAllDrives=True)
        with tmp_dest.open("wb") as fh:
            # 4 MB chunks keep memory usage well within Render's 512 MB limit
            downloader = MediaIoBaseDownload(fh, request, chunksize=4 * 1024 * 1024)
            done = False
            while not done:
                status, done = downloader.next_chunk()
                if status:
                    logger.info("Downloading %s: %d%%", fname, int(status.progress() * 100))

        tmp_dest.replace(dest)
        prev_state[fname] = {
            "id": fmeta["id"],
            "md5Checksum": fmeta.get("md5Checksum"),
            "modifiedTime": fmeta.get("modifiedTime"),
            "size": fmeta.get("size"),
        }
        downloaded.append(fname)

    sync_state_path.write_text(json.dumps(prev_state, indent=2), encoding="utf-8")
    return {
        "synced": len(missing) == 0,
        "downloaded": downloaded,
        "skipped": skipped,
        "missing": missing,
    }


def _embed_query_gemini(
    query: str,
    model_name: str,
    dim: int,
    api_key: str,
) -> np.ndarray:
    """Compute a normalized query vector via the Gemini Embedding API."""
    client = genai.Client(api_key=api_key)
    candidates = [model_name]
    if "text-embedding-004" in model_name:
        candidates.append(DEFAULT_EMBED_MODEL)

    last_err: Exception | None = None
    for candidate in candidates:
        try:
            resp = client.models.embed_content(
                model=candidate,
                contents=[query],
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_QUERY",
                    output_dimensionality=dim,
                ),
            )
            vec = np.asarray([resp.embeddings[0].values], dtype=np.float32)
            faiss.normalize_L2(vec)
            return vec
        except Exception as exc:
            last_err = exc
            logger.warning("Gemini embed_content failed on '%s': %s", candidate, exc)

    raise RuntimeError(f"Gemini embedding failed: {last_err}")


def _build_fts_query(query: str) -> str:
    """Build a safe SQLite FTS5 OR-query with quoted tokens (avoids AND/OR/NOT operator collisions)."""
    raw_tokens = re.findall(r"[A-Za-z0-9_]{2,}", query.lower())
    seen: set[str] = set()
    terms: list[str] = []
    for tok in raw_tokens:
        if tok in FTS_STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        terms.append(tok)
        if len(terms) >= 10:
            break
    if not terms:
        for tok in raw_tokens[:6]:
            if tok not in seen:
                seen.add(tok)
                terms.append(tok)
    return " OR ".join(f'"{t}"' for t in terms)


def _fts_search(conn: sqlite3.Connection, query: str, limit: int) -> list[tuple[int, float]]:
    """Run SQLite FTS5 BM25 keyword search over chunks_fts."""
    fts_q = _build_fts_query(query)
    if not fts_q:
        return []
    try:
        rows = conn.execute(
            "SELECT rowid, -bm25(chunks_fts) AS rank_score "
            "FROM chunks_fts WHERE chunks_fts MATCH ? "
            "ORDER BY bm25(chunks_fts) ASC LIMIT ?",
            (fts_q, limit),
        ).fetchall()
        return [(int(r[0]), float(r[1])) for r in rows]
    except sqlite3.Error as exc:
        logger.warning("FTS5 search skipped: %s", exc)
        return []


class VHDLKnowledgeBase:
    """Thread-safe Hybrid RAG retriever (memory-mapped FAISS + SQLite FTS5 BM25)."""

    def __init__(self, local_dir: Path) -> None:
        self.local_dir = local_dir
        self._lock = threading.RLock()
        self._index: faiss.Index | None = None
        self._conn: sqlite3.Connection | None = None
        self._config: dict[str, Any] = {}
        self._has_fts5: bool = False
        self._has_faiss_map: bool = False
        self.status: str = "initializing"
        self.error: str | None = None

    def load_from_disk(self) -> bool:
        """Memory-map FAISS index and open SQLite metadata/FTS5 DB in read-only mode."""
        faiss_path = self.local_dir / "vhdl_kb.faiss"
        db_path = self.local_dir / "vhdl_metadata.db"
        cfg_path = self.local_dir / "vector_db_config.json"

        if not (faiss_path.exists() and db_path.exists() and cfg_path.exists()):
            self.status = "degraded"
            self.error = "Vector DB files not present yet; run Phase 1 Colab pipeline first."
            return False

        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

            # Memory-map FAISS index read-only so Render container RSS stays under 512 MB
            mmap_flags = faiss.IO_FLAG_MMAP | faiss.IO_FLAG_READ_ONLY
            new_index = faiss.read_index(str(faiss_path), mmap_flags)
            new_conn = sqlite3.connect(
                f"file:{db_path}?mode=ro", uri=True, check_same_thread=False
            )
            tables = {
                row[0]
                for row in new_conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('chunks_fts', 'faiss_map')"
                ).fetchall()
            }

            with self._lock:
                if self._conn is not None:
                    self._conn.close()
                self._index = new_index
                self._conn = new_conn
                self._config = cfg
                self._has_fts5 = "chunks_fts" in tables
                self._has_faiss_map = "faiss_map" in tables
                self.status = "ready"
                self.error = None

            logger.info(
                "Loaded memory-mapped FAISS (%d vectors, dim=%d, fts5=%s, map=%s, model=%s)",
                new_index.ntotal,
                new_index.d,
                self._has_fts5,
                self._has_faiss_map,
                cfg.get("embedding_model", DEFAULT_EMBED_MODEL),
            )
            return True
        except Exception as exc:
            logger.exception("Failed loading vector DB from disk")
            self.status = "degraded"
            self.error = f"Vector DB load failed: {exc}"
            return False

    @property
    def total_vectors(self) -> int:
        with self._lock:
            return int(self._index.ntotal) if self._index is not None else 0

    @property
    def config(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._config)

    def search(
        self,
        query: str,
        difficulty: str | None = None,
        top_k: int = 6,
    ) -> list[CitationChunk]:
        """Hybrid retrieval: Gemini query vector (MMAP FAISS) fused with SQLite FTS5 BM25."""
        with self._lock:
            if self._index is None or self._conn is None:
                return []
            index_ref = self._index
            conn_ref = self._conn
            cfg_copy = dict(self._config)
            has_fts5 = self._has_fts5
            has_faiss_map = self._has_faiss_map

        fetch_k = max(top_k * 5, 20)
        vec_pairs: list[tuple[int, float]] = []

        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if api_key and index_ref.ntotal > 0:
            model_name = (
                cfg_copy.get("embedding_model")
                or os.environ.get("GEMINI_EMBED_MODEL", DEFAULT_EMBED_MODEL)
            ).strip()
            dim = int(cfg_copy.get("dimension") or index_ref.d or os.environ.get("GEMINI_EMBED_DIM", DEFAULT_EMBED_DIM))
            try:
                q_vec = _embed_query_gemini(query, model_name=model_name, dim=dim, api_key=api_key)
                with self._lock:
                    if self._index is not None and self._conn is not None:
                        k_search = min(fetch_k, max(1, self._index.ntotal))
                        scores, ids = self._index.search(q_vec, k_search)
                        raw_pairs = [
                            (int(fid), float(score))
                            for fid, score in zip(ids[0], scores[0])
                            if fid >= 0
                        ]
                        if raw_pairs and has_faiss_map:
                            ph = ",".join("?" for _ in raw_pairs)
                            mrows = self._conn.execute(
                                f"SELECT faiss_idx, chunk_id FROM faiss_map WHERE faiss_idx IN ({ph})",
                                [fid for fid, _ in raw_pairs],
                            ).fetchall()
                            fmap = {int(r[0]): int(r[1]) for r in mrows}
                            vec_pairs = [
                                (fmap[fid], score)
                                for fid, score in raw_pairs
                                if fid in fmap
                            ]
                        else:
                            vec_pairs = raw_pairs
            except Exception as exc:
                logger.warning("Vector search skipped due to embedding error: %s", exc)
        elif not api_key:
            logger.warning("GEMINI_API_KEY not set; skipping vector search.")

        fts_pairs: list[tuple[int, float]] = []
        if has_fts5:
            with self._lock:
                if self._conn is not None:
                    fts_pairs = _fts_search(self._conn, query, limit=fetch_k)

        if not vec_pairs and not fts_pairs:
            return []

        if vec_pairs and not fts_pairs:
            ranked_scores = {cid: score for cid, score in vec_pairs}
            ordered_ids = [cid for cid, _ in vec_pairs]
        else:
            fused: dict[int, float] = {}
            for rank, (cid, _) in enumerate(vec_pairs):
                fused[cid] = fused.get(cid, 0.0) + 1.2 / (60.0 + rank + 1.0)
            for rank, (cid, _) in enumerate(fts_pairs):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (60.0 + rank + 1.0)
            ordered_ids = [
                cid for cid, _ in sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
            ]
            ranked_scores = fused

        candidate_ids = ordered_ids[: max(top_k * 3, 24)]
        with self._lock:
            if self._conn is None:
                return []
            placeholders = ",".join("?" for _ in candidate_ids)
            rows = self._conn.execute(
                f"SELECT id, source_type, source_title, url_or_file, page_or_section, difficulty, topic, text "
                f"FROM chunks WHERE id IN ({placeholders})",
                candidate_ids,
            ).fetchall()
            by_id = {int(r[0]): r for r in rows}

        preferred: list[CitationChunk] = []
        general: list[CitationChunk] = []
        target_diff = difficulty.strip().lower() if difficulty else None

        for cid in candidate_ids:
            row = by_id.get(cid)
            if not row:
                continue
            chunk = CitationChunk(
                chunk_id=cid,
                score=round(float(ranked_scores.get(cid, 0.0)), 4),
                source_type=row[1],
                source_title=row[2],
                url_or_file=row[3],
                page_or_section=row[4],
                difficulty=row[5],
                topic=row[6],
                text=row[7],
            )
            if target_diff and chunk.difficulty.lower() == target_diff:
                preferred.append(chunk)
            else:
                general.append(chunk)

        return (preferred + general)[:top_k]

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
