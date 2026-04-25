from __future__ import annotations

import os
import tempfile
from typing import Iterable, List

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from argus.config import Settings


def _load_documents(paths: Iterable[str]):
    docs = []
    for path in paths:
        ext = os.path.splitext(path)[1].lower()
        if ext == ".pdf":
            docs.extend(PyPDFLoader(path).load())
        else:
            docs.extend(TextLoader(path, encoding="utf-8").load())
    return docs


def build_temp_kb(paths: List[str], settings: Settings) -> Chroma | None:
    if not paths:
        return None

    docs = _load_documents(paths)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    chunks = splitter.split_documents(docs)
    if not chunks:
        return None

    # Use per-run temp directory to avoid stale context across sessions.
    temp_dir = tempfile.mkdtemp(prefix="argus_chroma_")
    embeddings = OpenAIEmbeddings()
    return Chroma.from_documents(chunks, embeddings, persist_directory=temp_dir)

