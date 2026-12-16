"""AST-validated, process-isolated sandbox for rendering Schemdraw and Graphviz diagrams."""

from __future__ import annotations

import ast
import base64
from dataclasses import dataclass
import multiprocessing
import os
from pathlib import Path
import tempfile
from typing import Any

ALLOWED_IMPORTS = frozenset({
    "schemdraw",
    "schemdraw.elements",
    "schemdraw.logic",
    "graphviz",
    "math",
})

BANNED_CALL_NAMES = frozenset({
    "eval",
    "exec",
    "compile",
    "open",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "dir",
    "input",
    "breakpoint",
    "exit",
    "quit",
    "type",
    "object",
    "memoryview",
})

SAFE_AST_NODES = (
    ast.Module,
    ast.Expr,
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Set,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.If,
    ast.For,
    ast.With,
    ast.withitem,
    ast.Call,
    ast.Attribute,
    ast.Subscript,
    ast.Slice,
    ast.keyword,
    ast.Import,
    ast.ImportFrom,
    ast.alias,
    ast.JoinedStr,
    ast.FormattedValue,
    ast.ListComp,
    ast.DictComp,
    ast.SetComp,
    ast.GeneratorExp,
    ast.Starred,
    ast.comprehension,
    ast.operator,
    ast.unaryop,
    ast.boolop,
    ast.cmpop,
)


@dataclass(frozen=True)
class DiagramResult:
    """Output of sandboxed diagram rendering."""

    diagram_type: str
    code: str
    image_base64: str | None
    error: str | None = None


class SandboxSecurityError(ValueError):
    """Raised when diagram code violates AST sandbox rules."""


def validate_diagram_ast(code: str) -> None:
    """Strictly validate Python diagram code before execution."""
    if len(code) > 12000:
        raise SandboxSecurityError("Diagram code exceeds maximum 12 KB size limit.")

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise SandboxSecurityError(f"Syntax error in diagram code: {exc}") from exc

    for node in ast.walk(tree):
        if not isinstance(node, SAFE_AST_NODES):
            raise SandboxSecurityError(
                f"Disallowed Python construct: {type(node).__name__}"
            )

        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_IMPORTS:
                    raise SandboxSecurityError(f"Disallowed import: {alias.name}")

        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level != 0 or mod not in ALLOWED_IMPORTS:
                raise SandboxSecurityError(f"Disallowed from-import: {mod}")
            for alias in node.names:
                if alias.name == "*":
                    raise SandboxSecurityError("Wildcard imports are disallowed.")

        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise SandboxSecurityError(
                    f"Private/dunder attribute access blocked: {node.attr}"
                )

        elif isinstance(node, ast.Name):
            if node.id.startswith("_"):
                raise SandboxSecurityError(
                    f"Private/dunder identifier blocked: {node.id}"
                )

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BANNED_CALL_NAMES:
                raise SandboxSecurityError(f"Disallowed builtin call: {node.func.id}")

        elif isinstance(node, ast.For):
            # Guard loop bounds when iterating over range(...)
            if isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name):
                if node.iter.func.id == "range":
                    for arg in node.iter.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, int):
                            if abs(arg.value) > 80:
                                raise SandboxSecurityError("Loop range exceeds limit (80).")


def _worker_render(
    diagram_type: str,
    code: str,
    out_png_str: str,
    result_queue: Any,
) -> None:
    """Isolated worker process executing validated diagram code."""
    try:
        # Apply Linux CPU safeguard with generous margin for shared 0.1 vCPU containers
        try:
            import resource

            resource.setrlimit(resource.RLIMIT_CPU, (20, 20))
        except Exception:
            pass

        import math

        captured: dict[str, Any] = {}
        schemdraw = None
        elm = None
        logic = None
        orig_drawing_cls = None
        graphviz = None
        orig_digraph_cls = None
        orig_graph_cls = None

        if diagram_type == "schemdraw":
            os.environ["MPLBACKEND"] = "Agg"
            import matplotlib

            matplotlib.use("Agg", force=True)
            import matplotlib.pyplot as plt

            plt.show = lambda *args, **kwargs: None

            import schemdraw as _schemdraw
            import schemdraw.elements as _elm
            import schemdraw.logic as _logic

            schemdraw = _schemdraw
            elm = _elm
            logic = _logic
            orig_drawing_cls = schemdraw.Drawing

            class SafeDrawing(orig_drawing_cls):
                def __init__(self, *args: Any, **kwargs: Any) -> None:
                    kwargs.pop("file", None)
                    kwargs["show"] = False
                    super().__init__(*args, **kwargs)
                    captured["schemdraw"] = self

                def save(self, *args: Any, **kwargs: Any) -> None:
                    return None

                def draw(self, *args: Any, **kwargs: Any) -> Any:
                    return orig_drawing_cls.draw(self, show=False)

            schemdraw.Drawing = SafeDrawing
        else:
            import graphviz as _graphviz

            graphviz = _graphviz
            orig_digraph_cls = graphviz.Digraph
            orig_graph_cls = graphviz.Graph

            class SafeDigraph(orig_digraph_cls):
                def __init__(self, *args: Any, **kwargs: Any) -> None:
                    kwargs.pop("directory", None)
                    super().__init__(*args, **kwargs)
                    captured["graphviz"] = self

                def render(self, *args: Any, **kwargs: Any) -> str:
                    return ""

                def view(self, *args: Any, **kwargs: Any) -> str:
                    return ""

            class SafeGraph(orig_graph_cls):
                def __init__(self, *args: Any, **kwargs: Any) -> None:
                    kwargs.pop("directory", None)
                    super().__init__(*args, **kwargs)
                    captured["graphviz"] = self

                def render(self, *args: Any, **kwargs: Any) -> str:
                    return ""

                def view(self, *args: Any, **kwargs: Any) -> str:
                    return ""

            graphviz.Digraph = SafeDigraph
            graphviz.Graph = SafeGraph

        safe_builtins = {
            "range": range,
            "len": len,
            "min": min,
            "max": max,
            "abs": abs,
            "round": round,
            "int": int,
            "float": float,
            "str": str,
            "bool": bool,
            "list": list,
            "tuple": tuple,
            "dict": dict,
            "set": set,
            "enumerate": enumerate,
            "zip": zip,
            "sorted": sorted,
            "sum": sum,
            "True": True,
            "False": False,
            "None": None,
        }

        def safe_import(name: str, globals: Any = None, locals: Any = None, fromlist: Any = (), level: int = 0) -> Any:
            if level != 0 or name not in ALLOWED_IMPORTS:
                raise ImportError(f"Blocked import: {name}")
            if name == "math":
                return math
            if diagram_type == "schemdraw":
                if name == "schemdraw":
                    return schemdraw
                if name == "schemdraw.elements":
                    return elm if fromlist else schemdraw
                if name == "schemdraw.logic":
                    return logic if fromlist else schemdraw
            elif name == "graphviz":
                return graphviz
            raise ImportError(f"Blocked import: {name}")

        safe_builtins["__import__"] = safe_import

        env: dict[str, Any] = {
            "__builtins__": safe_builtins,
            "math": math,
        }
        if diagram_type == "schemdraw":
            env.update({"schemdraw": schemdraw, "elm": elm, "logic": logic})
        else:
            env.update({"graphviz": graphviz})

        with tempfile.TemporaryDirectory() as tmp_cwd:
            os.chdir(tmp_cwd)
            compiled = compile(code, "<diagram_sandbox>", "exec")
            exec(compiled, env, env)

            out_png = Path(out_png_str)
            if diagram_type == "schemdraw":
                drawing = captured.get("schemdraw")
                if drawing is None:
                    for val in env.values():
                        if isinstance(val, orig_drawing_cls):
                            drawing = val
                            break
                if drawing is None:
                    raise ValueError("No schemdraw.Drawing object was created.")
                if getattr(drawing, "fig", None) is None:
                    orig_drawing_cls.draw(drawing, show=False)
                orig_drawing_cls.save(drawing, str(out_png), dpi=180)
            else:
                graph_obj = captured.get("graphviz")
                if graph_obj is None:
                    for val in env.values():
                        if isinstance(val, (orig_digraph_cls, orig_graph_cls)):
                            graph_obj = val
                            break
                if graph_obj is None:
                    raise ValueError("No graphviz Digraph/Graph object was created.")
                graph_obj.attr(dpi="180")
                stem = str(out_png.with_suffix(""))
                if isinstance(graph_obj, orig_digraph_cls):
                    orig_digraph_cls.render(graph_obj, filename=stem, format="png", cleanup=True)
                else:
                    orig_graph_cls.render(graph_obj, filename=stem, format="png", cleanup=True)

            if not out_png.exists():
                raise RuntimeError("Diagram renderer produced no output PNG.")
            result_queue.put({"ok": True, "bytes": out_png.read_bytes()})
    except Exception as exc:
        result_queue.put({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


def render_diagram_safely(
    code: str,
    diagram_type: str | None = None,
    timeout_sec: float | None = None,
) -> DiagramResult:
    """Validate and render schemdraw/graphviz Python code in an isolated subprocess."""
    clean_code = code.strip()
    if not clean_code:
        return DiagramResult(diagram_type="none", code="", image_base64=None, error="Empty diagram code")

    if timeout_sec is None:
        timeout_sec = float(os.environ.get("DIAGRAM_RENDER_TIMEOUT", "30.0"))

    inferred_type = diagram_type
    if not inferred_type:
        inferred_type = "graphviz" if "graphviz" in clean_code or "Digraph" in clean_code else "schemdraw"

    try:
        validate_diagram_ast(clean_code)
    except SandboxSecurityError as exc:
        return DiagramResult(
            diagram_type=inferred_type,
            code=clean_code,
            image_base64=None,
            error=f"Security check rejected code: {exc}",
        )

    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()

    with tempfile.TemporaryDirectory() as tmp_dir:
        out_png = Path(tmp_dir) / "diagram.png"
        proc = ctx.Process(
            target=_worker_render,
            args=(inferred_type, clean_code, str(out_png), q),
            daemon=True,
        )
        proc.start()
        proc.join(timeout=timeout_sec)

        if proc.is_alive():
            proc.kill()
            proc.join(timeout=2)
            return DiagramResult(
                diagram_type=inferred_type,
                code=clean_code,
                image_base64=None,
                error=f"Diagram rendering timed out after {timeout_sec}s.",
            )

        if q.empty():
            return DiagramResult(
                diagram_type=inferred_type,
                code=clean_code,
                image_base64=None,
                error="Diagram worker exited unexpectedly without output.",
            )

        payload = q.get_nowait()
        if not payload.get("ok"):
            return DiagramResult(
                diagram_type=inferred_type,
                code=clean_code,
                image_base64=None,
                error=payload.get("error", "Unknown rendering error"),
            )

        b64 = base64.b64encode(payload["bytes"]).decode("ascii")
        return DiagramResult(
            diagram_type=inferred_type,
            code=clean_code,
            image_base64=b64,
            error=None,
        )
