"""REST API. Run: uvicorn bilingual_rag.api:app"""

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from .pipeline import Answer, RagPipeline


class Query(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    doc_lang: Literal["ar", "en"] | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.rag = RagPipeline.from_settings()
    yield


app = FastAPI(title="Bilingual RAG", lifespan=lifespan)


@app.get("/health")
def health(request: Request) -> dict:
    rag = request.app.state.rag
    return {"status": "ok", "chunks": len(rag.retriever.chunks), "generator": rag.generator.name}


@app.post("/ask")
def ask(query: Query, request: Request) -> Answer:
    return request.app.state.rag.ask(query.question, query.doc_lang)
