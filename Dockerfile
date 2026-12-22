FROM python:3.12-slim
WORKDIR /app

# CPU-only PyTorch keeps the image several gigabytes smaller.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[models]"
# Download the embedding model at build time so the container starts quickly.
ENV HF_HOME=/models
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('intfloat/multilingual-e5-small')"
COPY data ./data

RUN useradd --create-home app && chown -R app /models
USER app
EXPOSE 8000
CMD ["uvicorn", "bilingual_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
