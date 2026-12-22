# Bilingual RAG

Ask a question in Arabic or English and get an answer from policy documents, with its sources, or a clear refusal when the documents do not contain it.

The documents describe a **fictional** city, so everything here can be shared and reproduced.

## How it works

```mermaid
flowchart LR
    Q[Question<br/>Arabic or English] --> K[Keyword search<br/>BM25, Arabic-aware]
    Q --> D[Meaning search<br/>multilingual E5 + Qdrant]
    K --> F[Rank fusion]
    D --> F
    F --> G[LLM drafts JSON:<br/>answer + citations]
    G --> C{Checks}
    C -->|pass| A[Answer + sources]
    C -->|fail| R[Refusal]
```

| File | Job |
|:--|:--|
| `text.py` | Arabic spelling normalisation and light stemming |
| `documents.py` | One chunk per policy section |
| `retrieval.py` | BM25, Qdrant and reciprocal rank fusion |
| `generation.py` | Prompt, JSON parsing, answer checks, LLM providers |
| `evaluate.py` | Retrieval, citation and refusal scores |
| `api.py`, `app.py` | REST API and web demo |

An answer is blocked if it has no valid citation, or if it contains a number that is not in the cited source. These checks run in code, so they work with any model. They do not catch every mistake: a wrong statement without a number can still pass.

## Quick start

```bash
pip install -e ".[models,demo,dev]"
pytest
python app.py                          # web demo on http://localhost:7860
uvicorn bilingual_rag.api:app          # API on http://localhost:8000/docs
```

By default no language model is used: the demo copies the best matching section. To use one, copy `.env.example` to `.env`. It supports any OpenAI-compatible service (OpenAI, Ollama, Groq) and OCI Generative AI.

With Docker:

```bash
docker build -t bilingual-rag .
docker run -p 8000:8000 bilingual-rag
```

## Evaluation

There are 72 questions, half Arabic and half English: 60 that the documents answer and 12 that they do not. The questions avoid the wording of the documents on purpose. For example, "My phone was stolen, what now?" must find the section "Lost devices".

Keyword search results (30 questions per row, five results retrieved):

| Documents | Question | Method | Hit@1 | Hit@3 | MRR@5 |
|:--|:--|:--|--:|--:|--:|
| same language | English | plain split | 0.13 | 0.30 | 0.23 |
| same language | English | normalised | 0.17 | 0.40 | 0.29 |
| same language | Arabic | plain split | 0.20 | 0.33 | 0.27 |
| same language | Arabic | normalised | 0.20 | 0.47 | 0.31 |
| other language | both | both | 0.00 | 0.00 | 0.00 |

Keyword search struggles with reworded questions and cannot cross languages at all. That is the reason for adding multilingual embeddings.

To measure embeddings, the hybrid and a real language model, run [`notebooks/evaluate_on_colab.ipynb`](notebooks/evaluate_on_colab.ipynb) on a free Colab GPU. It writes the tables to `results/`.

## Limits

- The test set is small. With 30 questions per row, a difference of one or two questions means little.
- The documents are short and clean. Scanned PDFs and long tables would need more work.
- One person's wording shaped the questions. Real user questions would be a better test.

## Use your own documents

Add `name.en.md` or `name.ar.md` files to `data/corpus`, with one `## Title {#id}` heading per section.

MIT License.
