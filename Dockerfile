FROM python:3.12-slim
# Zero-dependency core: nothing to pip install.
WORKDIR /app
COPY mca_x/ ./mca_x/
COPY pyproject.toml README.md ./
RUN useradd --create-home --uid 10001 mcax && mkdir -p /data && chown mcax /data
USER mcax
ENV MCA_X_DB=/data/mca_x.db PYTHONUNBUFFERED=1
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/v1/health', timeout=4)"
CMD ["python3", "-m", "mca_x", "serve", "--host", "0.0.0.0", "--port", "8765", "--seed"]
