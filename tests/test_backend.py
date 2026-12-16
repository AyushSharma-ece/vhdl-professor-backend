"""Automated tests for sandbox security, response parsing, and FastAPI endpoints."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
from unittest.mock import patch

import faiss
from fastapi.testclient import TestClient
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app as backend_app
from diagram_sandbox import SandboxSecurityError, validate_diagram_ast
from llm_client import DualLLMClient, parse_professor_response
from rag_engine import VHDLKnowledgeBase


def test_ast_sandbox_blocks_unsafe_constructs() -> None:
    malicious_samples = [
        "import os\nos.system('id')",
        "from subprocess import run\nrun(['ls'])",
        "x = ().__class__.__bases__[0].__subclasses__()",
        "open('/etc/passwd').read()",
        "while True:\n    pass",
        "for i in range(10000):\n    pass",
    ]
    for code in malicious_samples:
        try:
            validate_diagram_ast(code)
            raise AssertionError(f"Expected SandboxSecurityError for: {code}")
        except SandboxSecurityError:
            pass


def test_ast_sandbox_accepts_valid_schemdraw_and_graphviz() -> None:
    sd_code = (
        "import schemdraw\n"
        "import schemdraw.logic as logic\n"
        "with schemdraw.Drawing(show=False) as d:\n"
        "    d.add(logic.And().label('A', 'in1'))\n"
    )
    gv_code = (
        "import graphviz\n"
        "dot = graphviz.Digraph()\n"
        "dot.edge('IDLE', 'RUN')\n"
    )
    validate_diagram_ast(sd_code)
    validate_diagram_ast(gv_code)


def test_parse_professor_response_extracts_vhdl_and_diagram() -> None:
    sample = (
        "Here is an AND gate.\n\n"
        "```vhdl\nentity and_gate is port(a, b : in std_logic; y : out std_logic); end;\n```\n\n"
        "```vhdl\n-- testbench\nwait for 10 ns;\n```\n\n"
        "```diagram-schemdraw\nimport schemdraw\nwith schemdraw.Drawing(show=False) as d:\n    pass\n```\n"
    )
    parsed = parse_professor_response(sample)
    assert len(parsed.vhdl_blocks) == 2
    assert parsed.vhdl_blocks[0]["title"].startswith("VHDL Design")
    assert parsed.vhdl_blocks[1]["title"].startswith("Testbench")
    assert parsed.diagram_type == "schemdraw"
    assert "schemdraw.Drawing" in (parsed.diagram_code or "")
    assert "diagram-schemdraw" not in parsed.markdown_text


def test_fastapi_endpoints_with_mocked_llm() -> None:
    fake_raw = (
        "### Explanation\nAn AND gate outputs `'1'` only when both inputs are `'1'`.\n\n"
        "```vhdl\nentity and_gate is port(a, b: in std_logic; y: out std_logic); end;\n```\n\n"
        "```diagram-schemdraw\nimport schemdraw\nimport schemdraw.logic as logic\n"
        "with schemdraw.Drawing(show=False) as d:\n    d.add(logic.And())\n```\n"
    )
    fake_png = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")

    with TestClient(backend_app.app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        s = client.get("/syllabus")
        assert s.status_code == 200
        assert len(s.json()["modules"]) == 3

        with (
            patch.object(
                backend_app.app.state.llm,
                "generate",
                return_value={"raw_text": fake_raw, "provider_used": "gemini", "model_used": "gemini-2.5-flash"},
            ),
            patch(
                "app.render_diagram_safely",
                return_value=type(
                    "R", (), {"diagram_type": "schemdraw", "code": "d", "image_base64": fake_png, "error": None}
                )(),
            ),
        ):
            r = client.post(
                "/ask",
                json={"question": "Explain an AND gate in VHDL", "difficulty": "Beginner"},
            )
            assert r.status_code == 200
            data = r.json()
            assert data["provider_used"] == "gemini"
            assert len(data["vhdl_code_blocks"]) == 1
            assert data["diagram"]["image_base64"] == fake_png

            r_chat = client.post(
                "/chat",
                json={"question": "Explain an AND gate in VHDL", "difficulty": "Beginner"},
            )
            assert r_chat.status_code == 200
            assert r_chat.json()["provider_used"] == "gemini"


def test_memory_mapped_faiss_and_gemini_query_embedding() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        dim = 8
        idx = faiss.IndexFlatIP(dim)
        vec = np.ones((1, dim), dtype=np.float32)
        faiss.normalize_L2(vec)
        idx.add(vec)
        faiss.write_index(idx, str(tmp / "vhdl_kb.faiss"))

        conn = sqlite3.connect(str(tmp / "vhdl_metadata.db"))
        conn.execute(
            "CREATE TABLE chunks (id INTEGER PRIMARY KEY, source_type TEXT, source_title TEXT, "
            "url_or_file TEXT, page_or_section TEXT, difficulty TEXT, topic TEXT, text TEXT)"
        )
        conn.execute(
            "INSERT INTO chunks VALUES (0, 'book', 'Free Range VHDL', 'free_range_vhdl.pdf', "
            "'page_10', 'Beginner', 'IEEE 1076 & Data Types', 'Signals update after process suspension.')"
        )
        conn.commit()
        conn.close()

        (tmp / "vector_db_config.json").write_text(
            json.dumps({"embedding_model": "gemini-embedding-001", "dimension": dim}),
            encoding="utf-8",
        )

        kb = VHDLKnowledgeBase(tmp)
        assert kb.load_from_disk() is True
        assert kb.status == "ready"
        assert kb.total_vectors == 1

        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}),
            patch("rag_engine._embed_query_gemini", return_value=vec),
        ):
            hits = kb.search("signal vs variable", difficulty="Beginner", top_k=2)
            assert len(hits) == 1
            assert hits[0].source_title == "Free Range VHDL"
        kb.close()


def test_hybrid_faiss_map_and_fts5_fallback() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        dim = 8
        idx = faiss.IndexFlatIP(dim)
        vec = np.ones((1, dim), dtype=np.float32)
        faiss.normalize_L2(vec)
        idx.add(vec)
        faiss.write_index(idx, str(tmp / "vhdl_kb.faiss"))

        conn = sqlite3.connect(str(tmp / "vhdl_metadata.db"))
        conn.execute(
            "CREATE TABLE chunks (id INTEGER PRIMARY KEY, source_type TEXT, source_title TEXT, "
            "url_or_file TEXT, page_or_section TEXT, difficulty TEXT, topic TEXT, text TEXT)"
        )
        conn.execute("CREATE TABLE faiss_map (faiss_idx INTEGER PRIMARY KEY, chunk_id INTEGER NOT NULL)")
        conn.execute(
            "CREATE VIRTUAL TABLE chunks_fts USING fts5("
            "source_title, page_or_section, difficulty, topic, text, "
            "content='chunks', content_rowid='id', tokenize='porter unicode61')"
        )
        conn.execute(
            "INSERT INTO chunks VALUES (10, 'book', 'Digital Design RTL', 'rtl.pdf', "
            "'page_42#c0', 'Intermediate', 'Finite State Machines', 'Moore state machine output depends only on state.')"
        )
        conn.execute(
            "INSERT INTO chunks VALUES (25, 'web', 'Surf-VHDL UART', 'https://surf-vhdl.com/uart', "
            "'UART#c0', 'Advanced', 'UART/SPI/I2C Protocols', 'AXI4-Lite slave uses awvalid, wvalid, and bresp handshakes.')"
        )
        conn.execute("INSERT INTO faiss_map VALUES (0, 10)")
        conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')")
        conn.commit()
        conn.close()

        (tmp / "vector_db_config.json").write_text(
            json.dumps({"embedding_model": "gemini-embedding-001", "dimension": dim, "has_faiss_map": True}),
            encoding="utf-8",
        )

        kb = VHDLKnowledgeBase(tmp)
        assert kb.load_from_disk() is True

        # Hybrid search combines faiss_map (chunk 10) + FTS5 match (chunk 25)
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}),
            patch("rag_engine._embed_query_gemini", return_value=vec),
        ):
            hits = kb.search("AXI4-Lite slave handshake state", difficulty="Advanced", top_k=2)
            ids = [h.chunk_id for h in hits]
            assert 25 in ids
            assert 10 in ids

        # Graceful FTS5 fallback even when Gemini embedding fails
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}),
            patch("rag_engine._embed_query_gemini", side_effect=RuntimeError("429 quota")),
        ):
            fts_hits = kb.search("AXI4-Lite slave handshake", difficulty="Advanced", top_k=2)
            assert len(fts_hits) >= 1
            assert fts_hits[0].chunk_id == 25
        kb.close()


def test_gemini_model_fallback_on_404() -> None:
    calls: list[str] = []

    class FakeModels:
        def generate_content(self, model: str, contents: object, config: object) -> object:
            calls.append(model)
            if model in ("gemini-2.5-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"):
                raise RuntimeError("503 UNAVAILABLE")
            return type("Resp", (), {"text": "Answer [Source: Free Range VHDL]"})()

    class FakeClient:
        def __init__(self, api_key: str, **kwargs: object) -> None:
            self.kwargs = kwargs
            self.models = FakeModels()

    with (
        patch.dict(os.environ, {"GEMINI_API_KEY": "test-key", "GEMINI_MODEL": "gemini-2.5-flash"}),
        patch("llm_client.genai.Client", FakeClient),
    ):
        llm = DualLLMClient()
        res = llm.generate("What is std_logic?", "Beginner", None, [], include_diagram=False)
        assert res["model_used"] == "gemini-3-flash-preview"
        assert calls == [
            "gemini-2.5-flash",
            "gemini-3.5-flash",
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-3-flash-preview",
        ]
