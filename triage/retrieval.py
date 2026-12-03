"""Similar-email retrieval: a per-tenant store of labelled examples (PLAN.md §4.8, F-13, F-14).

How it works, in plain words:
1. An *embedder* turns an email's text into a vector: a list of numbers that
   captures its meaning. Emails about the same thing get vectors that point the
   same way.
2. Each labelled email (text + category, subtype, urgency) is stored with its
   vector in a Chroma *collection*. Every tenant (business) has its own
   collection, `labeled_<tenant_id>`, so tenants never see each other's emails
   (hard rule #5).
3. For a new email, `similar()` embeds it and asks Chroma for the closest stored
   vectors. Each result carries a similarity from 0 (unrelated) to 1 (the same).
4. If even the best match is below `novelty_min_similarity`, the email is
   *novel*: we have never seen anything like it, so the judge should look (F-14).

Two embedders:
- `FastEmbedEmbedder`: the real model (BAAI/bge-small-en-v1.5, local, free).
- `FakeEmbedder`: a word-counting stand-in for tests: no download, no network.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from triage.dataset import DatasetEmail
from triage.sanitize import sanitize
from triage.schemas import EmailIn, Urgency
from triage.taxonomy import Taxonomy, UnknownLabelError

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # PLAN.md §4.8; EMBED_MODEL overrides it
DEFAULT_CHROMA_PATH = Path(__file__).resolve().parents[1] / "data" / "chroma"


def embed_model_from_env() -> str:
    """`$EMBED_MODEL` if set, else bge-small (local and free, so a default is safe)."""
    return os.environ.get("EMBED_MODEL", "").strip() or DEFAULT_EMBED_MODEL


def default_chroma_path() -> Path:
    """`$TRIAGE_CHROMA` if set, else data/chroma (not committed)."""
    value = os.environ.get("TRIAGE_CHROMA", "").strip()
    return Path(value) if value else DEFAULT_CHROMA_PATH


# Where an example came from (PLAN.md §4.8). The feedback loop adds the human_* ones.
Source = Literal["seed", "synthetic", "human_confirmed", "human_corrected"]
SOURCES: tuple[str, ...] = ("seed", "synthetic", "human_confirmed", "human_corrected")


class EmbedderMismatchError(RuntimeError):
    """The collection was built with another embedder; its vectors can't be compared."""


# --- Embedders -------------------------------------------------------------------------


class Embedder(Protocol):
    """Anything that turns texts into vectors. `name` identifies the model."""

    name: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class Retriever(Protocol):
    """What the pipeline needs from a store: its tenant, and similar examples."""

    tenant_id: str

    def similar(self, email: EmailIn) -> list[Example]: ...


class FakeEmbedder:
    """A deterministic test embedder: texts that share words get similar vectors.

    Each word is hashed to one of `dim` slots (+1 or -1), then the vector is
    scaled to length 1. md5 is used (not Python's `hash`) so results are the same
    on every run. Not meaningful beyond shared words; only for tests.
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.name = f"fake-bag-of-words-{dim}"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            digest = hashlib.md5(word.encode()).digest()
            slot = int.from_bytes(digest[:4], "big") % self.dim
            vec[slot] += 1.0 if digest[4] % 2 == 0 else -1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]


class FastEmbedEmbedder:
    """The real embedder: fastembed runs the model locally on the CPU.

    The model (~67 MB) is downloaded once on first use and cached. Imported
    lazily, so tests and rules-only runs never load it.
    """

    def __init__(self, model_name: str | None = None) -> None:
        from fastembed import TextEmbedding

        model_name = model_name or embed_model_from_env()

        self.name = model_name
        self._model = TextEmbedding(model_name=model_name)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        # Small batches: one big batch was ~10x slower on this machine (v0.4 check).
        return [vec.tolist() for vec in self._model.embed(list(texts), batch_size=8)]


# --- The store -------------------------------------------------------------------------


def make_client(path: str | Path) -> Any:
    """A Chroma client that saves to `path` on disk. Telemetry is switched off."""
    import chromadb
    from chromadb.config import Settings

    return chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))


@dataclass(frozen=True)
class Example:
    """One retrieved example: a past email and its correct labels."""

    example_id: str
    text: str
    category: str
    subtype: str | None
    urgency: Urgency
    source: str
    similarity: float  # 0 = unrelated, 1 = the same text


def example_text(email: EmailIn) -> str:
    """The text we embed and store: the sanitized subject + body (spoofed markers removed)."""
    clean = sanitize(email)
    return f"{clean.subject}\n{clean.body}".strip()


class ExampleStore:
    """Labelled examples for one tenant, in its own Chroma collection."""

    def __init__(self, taxonomy: Taxonomy, embedder: Embedder, client: Any) -> None:
        self.taxonomy = taxonomy
        self.tenant_id = taxonomy.tenant_id
        self.embedder = embedder
        self.collection_name = f"labeled_{self.tenant_id}"
        self._collection = client.get_or_create_collection(
            name=self.collection_name,
            # cosine: similarity depends on direction only, not on text length
            metadata={"hnsw:space": "cosine", "embedder": embedder.name},
            embedding_function=None,  # we always pass vectors; Chroma must not embed
        )
        stored = (self._collection.metadata or {}).get("embedder")
        if stored != embedder.name:
            raise EmbedderMismatchError(
                f"collection '{self.collection_name}' was built with '{stored}', "
                f"not '{embedder.name}'; rebuild it to switch models"
            )

    # --- writing ---

    def add(
        self,
        email: EmailIn,
        *,
        example_id: str,
        category: str,
        subtype: str | None,
        urgency: Urgency | str,
        source: Source,
        taxonomy_version: int | None = None,
    ) -> None:
        """Add (or replace, same id) one labelled example. Labels are checked first."""
        self.add_many([(email, example_id, category, subtype, urgency, source, taxonomy_version)])

    def add_many(
        self,
        items: Iterable[tuple[EmailIn, str, str, str | None, Urgency | str, str, int | None]],
    ) -> int:
        """Add several examples with one embedding call. All are checked before any is stored."""
        ids, texts, metas = [], [], []
        now = datetime.now(UTC).isoformat(timespec="seconds")
        for email, example_id, category, subtype, urgency, source, version in items:
            self._check_tenant(email)
            self._check_labels(category, subtype)
            ids.append(example_id)
            texts.append(example_text(email))
            metas.append(
                {
                    "category": category,
                    "subtype": subtype or "",  # Chroma metadata can't hold None
                    "urgency": Urgency(urgency).value,  # ValueError if unknown
                    "source": _check_source(source),
                    "taxonomy_version": self.taxonomy.version if version is None else version,
                    "created_at": now,
                }
            )
        if not ids:
            return 0
        self._collection.upsert(
            ids=ids, documents=texts, metadatas=metas, embeddings=self.embedder.embed(texts)
        )
        return len(ids)

    # --- reading ---

    def count(self) -> int:
        return self._collection.count()

    def similar(
        self, email: EmailIn, k: int | None = None, exclude_ids: Iterable[str] = ()
    ) -> list[Example]:
        """The k stored examples closest to `email`, most similar first.

        Only examples labelled with the current taxonomy version are returned.
        `exclude_ids` leaves examples out (e.g. the email itself in a feedback test).
        """
        self._check_tenant(email)
        k = self.taxonomy.thresholds.retrieval_k if k is None else k
        exclude = set(exclude_ids)
        total = self.count()
        if k <= 0 or total == 0:
            return []
        result = self._collection.query(
            query_embeddings=self.embedder.embed([example_text(email)]),
            n_results=min(k + len(exclude), total),
            where={"taxonomy_version": self.taxonomy.version},
            include=["documents", "metadatas", "distances"],
        )
        found = []
        for ex_id, text, meta, dist in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
            strict=True,
        ):
            if ex_id in exclude:
                continue
            found.append(
                Example(
                    example_id=ex_id,
                    text=text,
                    category=str(meta["category"]),
                    subtype=str(meta["subtype"]) or None,
                    urgency=Urgency(str(meta["urgency"])),
                    source=str(meta["source"]),
                    # cosine distance is 0..2; similarity = 1 - distance, kept in 0..1
                    similarity=min(1.0, max(0.0, 1.0 - float(dist))),
                )
            )
        return found[:k]

    # --- checks ---

    def _check_tenant(self, email: EmailIn) -> None:
        if email.tenant_id != self.tenant_id:
            raise ValueError(
                f"email tenant '{email.tenant_id}' does not match store tenant '{self.tenant_id}'"
            )

    def _check_labels(self, category: str, subtype: str | None) -> None:
        cat = self.taxonomy.get(category)
        if cat is None:
            raise UnknownLabelError(f"unknown category '{category}'")
        if subtype is not None and subtype not in cat.subtypes:
            raise UnknownLabelError(f"subtype '{subtype}' is not in category '{category}'")


def _check_source(source: str) -> str:
    if source not in SOURCES:
        raise ValueError(f"unknown source '{source}'; allowed: {SOURCES}")
    return source


# --- Helpers ---------------------------------------------------------------------------


def seed_store(store: ExampleStore, emails: Iterable[DatasetEmail]) -> int:
    """Load the dataset's `seed` emails into the store; `eval` emails are never added.

    Hard rule #6: eval emails are only for measuring, so they must never be
    examples. Re-seeding replaces by id, so running it twice adds nothing new.
    Returns how many seed emails were stored.
    """
    items = [
        (
            e.to_email_in(store.tenant_id),
            e.id,
            e.gold_category,
            e.gold_subtype,
            e.gold_urgency,
            "seed",
            None,
        )
        for e in emails
        if e.split == "seed"
    ]
    return store.add_many(items)


def is_novel(found: Sequence[Example], min_similarity: float) -> bool:
    """Novel = nothing in the store is similar enough (or the store is empty)."""
    return not found or found[0].similarity < min_similarity
