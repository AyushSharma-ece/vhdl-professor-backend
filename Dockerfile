FROM python:3.11-slim

# System packages needed for Graphviz rendering (`dot`), FAISS OpenMP (`libgomp1`), and fonts
RUN apt-get update && apt-get install -y --no-install-recommends \
    graphviz \
    fonts-dejavu-core \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Non-root container user for secure cloud hosting (Render / Docker)
RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user . /app

RUN mkdir -p /tmp/vhdl_vector_db /tmp/matplotlib \
    && chown -R user:user /tmp/vhdl_vector_db /tmp/matplotlib

USER user
ENV HOME=/home/user \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    MPLBACKEND=Agg \
    PORT=10000

EXPOSE 10000

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
