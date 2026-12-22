"""Load Markdown policies and split them into one chunk per section."""

import re
from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

_HEADING = re.compile(r"^## (?P<title>.+?) \{#(?P<anchor>[\w-]+)\}\s*$", re.M)


@dataclass(frozen=True)
class Chunk:
    id: str  # e.g. "leave#annual/en/0"
    section: str  # e.g. "leave#annual", identical in both languages
    lang: str
    title: str
    text: str

    @property
    def searchable(self) -> str:
        return f"{self.title}\n{self.text}"


def load_corpus(folder: str | Path, chunk_size: int = 900, overlap: int = 120) -> list[Chunk]:
    """Read every `<name>.<lang>.md` file. Long sections are split further."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    chunks: list[Chunk] = []
    for path in sorted(Path(folder).glob("*.*.md")):
        name, lang = path.name.split(".")[:2]
        raw = path.read_text(encoding="utf-8")
        doc_title = raw.splitlines()[0].lstrip("# ").strip()
        heads = list(_HEADING.finditer(raw))
        for head, following in zip(heads, heads[1:] + [None], strict=True):
            body = raw[head.end() : following.start() if following else len(raw)].strip()
            section = f"{name}#{head['anchor']}"
            for i, piece in enumerate(splitter.split_text(body)):
                title = f"{doc_title} > {head['title']}"
                chunks.append(Chunk(f"{section}/{lang}/{i}", section, lang, title, piece))
    if not chunks:
        raise ValueError(
            f"No '<name>.<lang>.md' files with '## Title {{#id}}' headings in {folder}"
        )
    return chunks
