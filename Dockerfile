FROM python:3.12-slim
# Production image: zero-dependency core + production extras by default
# (Postgres, PDF, OpenZL, zstd, Fernet encryption — real codecs/crypto in
# the shipped profile; capability detection remains for bare-metal).
# Local sentence-transformers is intentionally NOT baked in (large); use a
# hosted/Ollama/llama.cpp/vLLM embedding endpoint, or build with
# --build-arg INSTALL_EXTRAS=all on a host that can carry it.
ARG INSTALL_EXTRAS=production
ARG NATIVE_MARCH=0
WORKDIR /app
COPY pyproject.toml README.md ./
COPY mca_x/ ./mca_x/
COPY database/ ./database/
COPY scripts/ ./scripts/
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev \
 && MCA_X_NATIVE_MARCH=${NATIVE_MARCH} python3 scripts/build_native.py \
 && apt-get purge -y gcc libc6-dev && apt-get autoremove -y && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir ".[${INSTALL_EXTRAS}]" \
 && useradd --create-home --uid 10001 mcax \
 && mkdir -p /data && chown -R mcax:mcax /app /data
USER mcax
ENV MCA_X_DB=/data/mca_x.db PYTHONUNBUFFERED=1 MCA_X_HOST=0.0.0.0 MCA_X_PORT=8765
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --retries=3 --start-period=10s \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/v1/health', timeout=4)"
# Fail-closed: without MCA_X_API_KEYS (or MCA_X_DEV_MODE=1) the server
# refuses to start. DATABASE_URL selects the Postgres+pgvector backend.
CMD ["python3", "-m", "mca_x", "serve", "--host", "0.0.0.0", "--port", "8765"]
