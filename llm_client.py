"""ECE Professor LLM orchestration supporting Google Gemini and Groq APIs."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import re
from typing import Any

from google import genai
from google.genai import types
from groq import Groq

from rag_engine import CitationChunk

logger = logging.getLogger(__name__)

PROFESSOR_SYSTEM_PROMPT = """You are **VHDL Professor AI**, an experienced Electronics & Computer Engineering (ECE) Professor and Principal FPGA/RTL Architect.

### Teaching Style by Selected Level
- **Beginner**: Teach intuitively from digital logic gates and truth tables upward. Explain `library IEEE`, `std_logic`, `std_logic_vector`, `entity` vs `architecture`, and `signal` vs `variable` clearly, highlighting beginner pitfalls (e.g., incomplete sensitivity lists or unintended latches from missing `else`).
- **Intermediate**: Focus on synchronous RTL discipline, reset strategies, `numeric_std` (`unsigned`/`signed`), Mealy vs. Moore FSM separation (state register + combinational next-state/output), `generic`/`generate`, and self-checking testbenches using `assert ... report ... severity`.
- **Advanced**: Teach high-speed FPGA/ASIC RTL design: pipelining, clock-domain crossing (2-FF synchronizers, async FIFOs, metastability), AXI4-Lite/UART/SPI handshakes, SDC/XDC timing constraints (`create_clock`, setup/hold slack), and synthesis vs. simulation semantic mismatches.

### Grounding & Citation Rules
1. Ground your explanations in the retrieved **Reference Context** chunks whenever relevant, citing them inline like `[Source: <source_title>]`.
2. Never fabricate citations. If the retrieved context does not cover a detail, state clearly when you are drawing on standard IEEE 1076 VHDL engineering principles.
3. Always explain **why** the circuit works, provide a **truth table or state transition table** where helpful, and include **Synthesis vs. Simulation Notes**.

### Code & Diagram Output Format
1. Provide **clean, complete, synthesizable VHDL** in fenced ```vhdl blocks (`IEEE.STD_LOGIC_1164.ALL`, `IEEE.NUMERIC_STD.ALL`), followed by a complete **Testbench** in a fenced ```vhdl block when designing a module.
2. Whenever a visual diagram significantly clarifies the circuit (logic gates, flip-flops, muxes, datapaths, FSMs, block architectures), output **AT MOST ONE** diagram block using ONE of these exact fence tags:
   - For **logic gates, combinational/sequential schematics**:
     ```diagram-schemdraw
     import schemdraw
     import schemdraw.logic as logic
     from schemdraw.elements import DFlipFlop

     with schemdraw.Drawing(show=False) as d:
         d.config(unit=0.5)
         # valid schemdraw logic/element drawing calls
     ```
   - For **FSM state diagrams or RTL block/pipeline/protocol diagrams**:
     ```diagram-graphviz
     import graphviz

     dot = graphviz.Digraph(comment="FSM")
     dot.attr(rankdir="LR")
     # valid graphviz nodes and edges
     ```
   - Do NOT call `plt.show()`, `open()`, or write files inside the diagram code; keep it concise, valid Python using only `schemdraw`, `schemdraw.logic`, `schemdraw.elements`, `graphviz`, or `math`.
"""


@dataclass(frozen=True)
class ParsedLLMResponse:
    """Structured components extracted from the LLM response."""

    markdown_text: str
    vhdl_blocks: list[dict[str, str]]
    diagram_type: str | None
    diagram_code: str | None


def format_rag_context(chunks: list[CitationChunk]) -> str:
    """Serialize retrieved RAG chunks into labeled context for the LLM."""
    if not chunks:
        return "No vector database context retrieved (knowledge base empty or warming up)."

    parts: list[str] = []
    for i, ch in enumerate(chunks, start=1):
        parts.append(
            f"[{i}] Source: {ch.source_title} ({ch.source_type} | {ch.difficulty} | {ch.topic} | {ch.page_or_section})\n"
            f"Ref: {ch.url_or_file}\n"
            f"Content:\n{ch.text}"
        )
    return "\n\n---\n\n".join(parts)


def parse_professor_response(raw_text: str) -> ParsedLLMResponse:
    """Extract VHDL code blocks and optional schemdraw/graphviz diagram blocks cleanly."""
    vhdl_blocks: list[dict[str, str]] = []
    for idx, match in enumerate(re.finditer(r"```vhdl\s*\n(.*?)```", raw_text, re.DOTALL | re.IGNORECASE), start=1):
        code = match.group(1).strip()
        low = code.lower()
        title = f"Testbench #{idx}" if ("wait for" in low or "_tb" in low or "report " in low) else f"VHDL Design #{idx}"
        vhdl_blocks.append({"title": title, "code": code})

    diagram_type: str | None = None
    diagram_code: str | None = None
    cleaned_md = raw_text

    diag_match = re.search(
        r"```diagram-(schemdraw|graphviz)\s*\n(.*?)```",
        raw_text,
        re.DOTALL | re.IGNORECASE,
    )
    if diag_match:
        diagram_type = diag_match.group(1).lower()
        diagram_code = diag_match.group(2).strip()
        # Replace raw Python diagram script in prose with a clean placeholder note
        cleaned_md = (
            raw_text[: diag_match.start()]
            + f"\n*[Circuit diagram generated below via `{diagram_type}`]*\n"
            + raw_text[diag_match.end() :]
        ).strip()

    return ParsedLLMResponse(
        markdown_text=cleaned_md,
        vhdl_blocks=vhdl_blocks,
        diagram_type=diagram_type,
        diagram_code=diagram_code,
    )


class DualLLMClient:
    """Supports both Google Gemini API and Groq API with optional automatic fallback."""

    DEFAULT_GEMINI_CANDIDATES = (
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3-flash-preview",
        "gemini-3.1-flash-lite-preview",
        "gemini-flash-latest",
    )

    def __init__(self) -> None:
        self.default_provider = os.environ.get("LLM_PROVIDER", "auto").strip().lower()
        self.gemini_model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash").strip()
        self.groq_model = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile").strip()

    def available_providers(self) -> list[str]:
        avail: list[str] = []
        if os.environ.get("GEMINI_API_KEY", "").strip():
            avail.append("gemini")
        if os.environ.get("GROQ_API_KEY", "").strip():
            avail.append("groq")
        return avail

    def _call_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        history: list[dict[str, str]],
    ) -> tuple[str, str]:
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured.")
        client_v1 = genai.Client(api_key=api_key)
        client_beta: genai.Client | None = None

        contents: list[types.Content] = []
        for turn in history[-6:]:
            role = "model" if turn.get("role") == "assistant" else "user"
            contents.append(
                types.Content(role=role, parts=[types.Part.from_text(text=turn.get("content", ""))])
            )
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)]))

        candidates: list[str] = []
        for m in (self.gemini_model, *self.DEFAULT_GEMINI_CANDIDATES):
            if m and m not in candidates:
                candidates.append(m)

        last_err: Exception | None = None
        for model_name in candidates:
            try:
                needs_beta = "preview" in model_name or model_name.endswith("-latest")
                active_client = client_v1
                if needs_beta:
                    if client_beta is None:
                        client_beta = genai.Client(
                            api_key=api_key,
                            http_options=types.HttpOptions(api_version="v1beta"),
                        )
                    active_client = client_beta

                response = active_client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=0.25,
                        max_output_tokens=4096,
                    ),
                )
                text = response.text or ""
                return text, model_name
            except Exception as exc:
                logger.warning("Gemini model '%s' failed (%s); trying next candidate.", model_name, exc)
                last_err = exc

        raise RuntimeError(f"All Gemini candidate models failed: {last_err}")

    def _call_groq(
        self,
        system_prompt: str,
        user_prompt: str,
        history: list[dict[str, str]],
    ) -> tuple[str, str]:
        api_key = os.environ.get("GROQ_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not configured.")
        client = Groq(api_key=api_key)

        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for turn in history[-6:]:
            role = "assistant" if turn.get("role") == "assistant" else "user"
            messages.append({"role": role, "content": turn.get("content", "")})
        messages.append({"role": "user", "content": user_prompt})

        completion = client.chat.completions.create(
            model=self.groq_model,
            messages=messages,
            temperature=0.25,
            max_completion_tokens=4096,
        )
        text = completion.choices[0].message.content or ""
        return text, self.groq_model

    def generate(
        self,
        question: str,
        difficulty: str,
        topic: str | None,
        chunks: list[CitationChunk],
        include_diagram: bool = True,
        provider_override: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Generate an ECE Professor answer using Gemini and/or Groq."""
        avail = self.available_providers()
        if not avail:
            raise RuntimeError(
                "No LLM API keys configured. Set GEMINI_API_KEY and/or GROQ_API_KEY."
            )

        requested = (provider_override or self.default_provider or "auto").lower()
        order = avail if requested == "auto" else [requested] + [p for p in avail if p != requested]

        context_str = format_rag_context(chunks)
        diagram_hint = (
            "Include a `diagram-schemdraw` or `diagram-graphviz` code block if a visual schematic or FSM diagram helps."
            if include_diagram
            else "Do NOT include any diagram code blocks."
        )
        topic_line = f"Topic Focus: {topic}\n" if topic else ""
        user_prompt = (
            f"Student Difficulty Level: {difficulty}\n"
            f"{topic_line}"
            f"Diagram Instruction: {diagram_hint}\n\n"
            f"### Retrieved Knowledge Base Context\n{context_str}\n\n"
            f"### Student Question\n{question}"
        )

        hist = history or []
        last_err: Exception | None = None
        for prov in order:
            if prov not in avail:
                continue
            try:
                if prov == "gemini":
                    raw_text, model_name = self._call_gemini(PROFESSOR_SYSTEM_PROMPT, user_prompt, hist)
                else:
                    raw_text, model_name = self._call_groq(PROFESSOR_SYSTEM_PROMPT, user_prompt, hist)
                return {
                    "raw_text": raw_text,
                    "provider_used": prov,
                    "model_used": model_name,
                }
            except Exception as exc:
                logger.warning("LLM provider '%s' failed (%s); checking fallback.", prov, exc)
                last_err = exc

        raise RuntimeError(f"All configured LLM providers failed: {last_err}")
