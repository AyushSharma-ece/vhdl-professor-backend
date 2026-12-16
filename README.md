# VHDL Professor AI — 24/7 Cloud Backend (Render Free Tier + Google Drive FAISS)

Ultra-lightweight FastAPI RAG and circuit-diagram API server optimized for **Render.com Free Tier (512 MB RAM)** using:
- **Gemini Embedding API** (`gemini-embedding-001`, `768` dims) for zero local torch/model RAM overhead
- **Memory-mapped FAISS (`faiss.IO_FLAG_MMAP`)** + read-only SQLite metadata synced from Google Drive at startup
- **Dual LLM support** (Google Gemini + Groq) + sandboxed `schemdraw` / `graphviz` PNG rendering

## Render Blueprint Deployment
Push this `/backend` folder to a GitHub repository and deploy via **New → Blueprint** using `render.yaml`.

### Required Render Environment Variables (`sync: false` Secrets)
- `GOOGLE_SERVICE_ACCOUNT_JSON`: Full JSON content (or base64) of a GCP Service Account key with **Viewer** access to Google Drive folder `1gl1LmXSy5WJam_Qgdgf_CxU86HrcCat3` (`/VHDL_Professor_AI/vector_db`).
- `GEMINI_API_KEY`: Google Gemini API key (required for Gemini query embeddings and/or Gemini chat).
- `GROQ_API_KEY`: Groq API key (used when `LLM_PROVIDER=groq` or as automatic fallback).
- `API_ACCESS_TOKEN`: *(Optional)* Bearer token guarding `/ask`, `/chat`, `/render-diagram`, and `/sync-kb`.
