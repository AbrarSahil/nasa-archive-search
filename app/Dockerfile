FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH FASTEMBED_CACHE_PATH=/home/user/.cache/fastembed
WORKDIR /home/user/app

# No PyTorch: the embedding model runs on ONNX Runtime via FastEmbed (small image, low RAM)
COPY --chown=user requirements.txt .
RUN pip install --user -r requirements.txt

# Download the embedding model at build time so start-up needs no download
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('sentence-transformers/all-MiniLM-L6-v2')"

COPY --chown=user . .

# Cloud hosts (e.g. Render) pass the port in $PORT; default 7860 locally
EXPOSE 7860
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860}"]
