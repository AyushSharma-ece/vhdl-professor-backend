"""FastAPI server for VHDL Professor AI (24/7 Render Free Tier deployment)."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import shutil
import time
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from diagram_sandbox import render_diagram_safely
from llm_client import DualLLMClient, parse_professor_response
from rag_engine import VHDLKnowledgeBase, sync_vector_db_from_drive

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

LOCAL_VECTOR_DB_DIR = Path(os.environ.get("LOCAL_VECTOR_DB_DIR", "/tmp/vhdl_vector_db"))
GDRIVE_FOLDER_ID = os.environ.get("GDRIVE_VECTOR_DB_FOLDER_ID", "").strip()

SYLLABUS_MODULES = [
    {
        "level": "Beginner",
        "title": "Digital Logic Gates & VHDL Anatomy",
        "topics": [
            "Entity vs Architecture & IEEE 1164 std_logic",
            "Basic Gates (AND, OR, NOT, XOR) & Truth Tables",
            "Signal vs Variable Assignment Semantics",
            "Concurrent vs Sequential Statements",
        ],
    },
    {
        "level": "Intermediate",
        "title": "Combinational, Sequential & Testbench RTL",
        "topics": [
            "Multiplexers, Decoders & Priority Encoders (Avoiding Latches)",
            "D Flip-Flops, Counters & Synchronous Resets",
            "Mealy vs Moore Finite State Machines (Two-Process Pattern)",
            "Self-Checking VHDL Testbenches (assert, report, stimulus)",
        ],
    },
    {
        "level": "Advanced",
        "title": "FPGA Architecture, Protocols & Timing Closure",
        "topics": [
            "Pipelining & Datapath Throughput Optimization",
            "UART Transmitter/Receiver & SPI Master Design",
            "AXI4-Lite Slave Register Interface",
            "Clock Domain Crossing (CDC) & SDC/XDC Timing Constraints",
        ],
    },
]


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=6000)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=4000)
    difficulty: Literal["Beginner", "Intermediate", "Advanced"] = "Beginner"
    topic: str | None = Field(default=None, max_length=200)
    provider: Literal["auto", "gemini", "groq"] = "auto"
    include_diagram: bool = True
    top_k: int = Field(default=6, ge=1, le=15)
    history: list[ChatTurn] = Field(default_factory=list)


class RenderDiagramRequest(BaseModel):
    code: str = Field(..., min_length=5, max_length=12000)
    diagram_type: Literal["schemdraw", "graphviz"] | None = None


def verify_api_token(authorization: str | None = Header(default=None)) -> None:
    """Optional Bearer token guard when API_ACCESS_TOKEN is configured."""
    expected = os.environ.get("API_ACCESS_TOKEN", "").strip()
    if not expected:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token.")
    provided = authorization.removeprefix("Bearer ").strip()
    if provided != expected:
        raise HTTPException(status_code=403, detail="Invalid API access token.")


def _init_kb_sync(kb: VHDLKnowledgeBase, force_download: bool = False) -> dict[str, Any]:
    """Download vector DB from Google Drive (if configured) and memory-map FAISS."""
    sync_info: dict[str, Any] = {"synced": False}
    if GDRIVE_FOLDER_ID:
        try:
            sync_info = sync_vector_db_from_drive(
                GDRIVE_FOLDER_ID, LOCAL_VECTOR_DB_DIR, force=force_download
            )
            logger.info("Drive sync status: %s", sync_info)
        except Exception as exc:
            logger.exception("Google Drive vector_db sync failed")
            sync_info = {"synced": False, "error": str(exc)}

    loaded = kb.load_from_disk()
    return {"loaded": loaded, "sync": sync_info}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize Drive-backed memory-mapped FAISS RAG in background so Render port 10000 binds immediately."""
    kb = VHDLKnowledgeBase(LOCAL_VECTOR_DB_DIR)
    llm = DualLLMClient()
    app.state.kb = kb
    app.state.llm = llm
    app.state.last_sync = {}

    async def _startup_task() -> None:
        res = await asyncio.to_thread(_init_kb_sync, kb, False)
        app.state.last_sync = res

    app.state.init_task = asyncio.create_task(_startup_task())
    try:
        yield
    finally:
        if not app.state.init_task.done():
            app.state.init_task.cancel()
        kb.close()


app = FastAPI(
    title="VHDL Professor AI API",
    version="1.0.0",
    description="24/7 RAG + Sandboxed Circuit Diagram API for VHDL teaching & RTL design.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
@app.get("/health")
def health() -> dict[str, Any]:
    kb: VHDLKnowledgeBase = app.state.kb
    llm: DualLLMClient = app.state.llm
    return {
        "status": "ok",
        "rag_status": kb.status,
        "rag_error": kb.error,
        "total_vectors": kb.total_vectors,
        "embedding_provider": "gemini_api",
        "embedding_model": kb.config.get("embedding_model") or os.environ.get("GEMINI_EMBED_MODEL", "gemini-embedding-001"),
        "vector_db_config": kb.config,
        "available_llm_providers": llm.available_providers(),
        "graphviz_dot_available": shutil.which("dot") is not None,
        "last_sync": app.state.last_sync,
    }


@app.get("/syllabus")
def get_syllabus() -> dict[str, Any]:
    return {"modules": SYLLABUS_MODULES}


@app.post("/sync-kb", dependencies=[Depends(verify_api_token)])
async def sync_kb(force: bool = False) -> dict[str, Any]:
    kb: VHDLKnowledgeBase = app.state.kb
    res = await asyncio.to_thread(_init_kb_sync, kb, force)
    app.state.last_sync = res
    return {
        "rag_status": kb.status,
        "total_vectors": kb.total_vectors,
        "details": res,
    }


@app.post("/render-diagram", dependencies=[Depends(verify_api_token)])
async def render_diagram(req: RenderDiagramRequest) -> dict[str, Any]:
    res = await asyncio.to_thread(render_diagram_safely, req.code, req.diagram_type)
    return {
        "diagram_type": res.diagram_type,
        "code": res.code,
        "image_base64": res.image_base64,
        "error": res.error,
    }


@app.post("/ask", dependencies=[Depends(verify_api_token)])
@app.post("/chat", dependencies=[Depends(verify_api_token)])
async def ask_professor(req: AskRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    kb: VHDLKnowledgeBase = app.state.kb
    llm: DualLLMClient = app.state.llm

    chunks = await asyncio.to_thread(
        kb.search, req.question, req.difficulty, req.top_k
    )

    try:
        llm_out = await asyncio.to_thread(
            llm.generate,
            req.question,
            req.difficulty,
            req.topic,
            chunks,
            req.include_diagram,
            req.provider,
            [t.model_dump() for t in req.history],
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    parsed = parse_professor_response(llm_out["raw_text"])

    diagram_payload: dict[str, Any] | None = None
    if req.include_diagram and parsed.diagram_code:
        dres = await asyncio.to_thread(
            render_diagram_safely, parsed.diagram_code, parsed.diagram_type
        )
        diagram_payload = {
            "type": dres.diagram_type,
            "code": dres.code,
            "image_base64": dres.image_base64,
            "error": dres.error,
        }

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "answer_markdown": parsed.markdown_text,
        "vhdl_code_blocks": parsed.vhdl_blocks,
        "citations": [
            {
                "source_type": c.source_type,
                "source_title": c.source_title,
                "url_or_file": c.url_or_file,
                "page_or_section": c.page_or_section,
                "difficulty": c.difficulty,
                "topic": c.topic,
                "score": c.score,
            }
            for c in chunks
        ],
        "diagram": diagram_payload,
        "provider_used": llm_out["provider_used"],
        "model_used": llm_out["model_used"],
        "rag_status": kb.status,
        "latency_ms": latency_ms,
    }
