from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    model_name: str = "gpt-4o-mini"
    top_k_web_results: int = 5
    max_revision_loops: int = 1
    chunk_size: int = 1200
    chunk_overlap: int = 150
    chroma_dir: str = ".argus_chroma"


def load_settings() -> Settings:
    load_dotenv()
    return Settings(
        model_name=os.getenv("ARGUS_MODEL", "gpt-4o-mini"),
    )

