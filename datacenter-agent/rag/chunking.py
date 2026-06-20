"""
Chunking — Strategy Pattern with OOP Hierarchy.

Provides structured document splitting with:
  - Chunk dataclass: rich metadata per chunk (parent section, prev/next IDs, etc.)
  - ChunkingStrategy ABC: defines the chunk(text, source) interface
  - 5 concrete strategies:
      MarkdownSectionChunker:    splits on ## / ### headers with overlap
      SensorSchemaChunker:       one chunk per sensor (structured parsing)
      ProcedureChunker:          one chunk per anomaly procedure block
      RecursiveCharacterChunker: fallback split by paragraphs → sentences → chars
      EventChunker:              formats anomaly events for embedding
"""

import re
import hashlib
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

from rag.base import BaseChunker


@dataclass
class Chunk:
    """
    Structured chunk with rich metadata for RAG indexing.

    Every chunk carries enough context to:
      - Identify its source document and position
      - Reconstruct its neighborhood (prev/next chunk IDs)
      - Tag its document type for filtered retrieval
      - Estimate its token footprint for context budgeting
    """
    text: str
    chunk_id: str                       # deterministic hash-based ID
    source: str                         # e.g., "sensor_schemas.md"
    parent_section: str = ""            # e.g., "## Power Subsystem"
    chunk_index: int = 0                # position within document
    total_chunks: int = 0               # how many chunks the doc was split into
    token_count: int = 0                # approximate token count
    metadata: Dict[str, Any] = field(default_factory=dict)
    prev_chunk_id: Optional[str] = None
    next_chunk_id: Optional[str] = None

    def to_chroma_metadata(self) -> Dict[str, Any]:
        """Flatten metadata for ChromaDB storage (str/int/float values only)."""
        meta = {
            "source": self.source,
            "parent_section": self.parent_section,
            "chunk_index": self.chunk_index,
            "total_chunks": self.total_chunks,
            "token_count": self.token_count,
        }
        if self.prev_chunk_id:
            meta["prev_chunk_id"] = self.prev_chunk_id
        if self.next_chunk_id:
            meta["next_chunk_id"] = self.next_chunk_id
        # Merge extra metadata (filter non-storable types)
        for k, v in self.metadata.items():
            if isinstance(v, (str, int, float, bool)):
                meta[k] = v
        return meta


def _generate_chunk_id(source: str, index: int, text: str) -> str:
    """Generate a deterministic chunk ID from source + index + content hash."""
    content_hash = hashlib.md5(text.encode()).hexdigest()[:8]
    return f"{source}_{index}_{content_hash}"


def _estimate_tokens(text: str) -> int:
    """Approximate token count (1 token ≈ 4 chars for English text)."""
    return max(1, len(text) // 4)


def _link_chunks(chunks: List[Chunk]) -> List[Chunk]:
    """Set prev/next chunk IDs and total_chunks on a list of chunks."""
    total = len(chunks)
    for i, chunk in enumerate(chunks):
        chunk.total_chunks = total
        chunk.chunk_index = i
        if i > 0:
            chunk.prev_chunk_id = chunks[i - 1].chunk_id
        if i < total - 1:
            chunk.next_chunk_id = chunks[i + 1].chunk_id
    return chunks


# ═══════════════════════════════════════════════════
# Concrete Strategies
# ═══════════════════════════════════════════════════


class MarkdownSectionChunker(BaseChunker):
    """
    Splits markdown documents on ## / ### headers with configurable overlap.

    Overlap ensures context isn't lost at section boundaries — the tail
    of the previous chunk is prepended to the next chunk.
    """

    def __init__(
        self,
        max_chars: int = 1500,
        chunk_overlap: int = 200,
        doc_type: str = "markdown",
    ):
        self._max_chars = max_chars
        self._overlap = chunk_overlap
        self._doc_type = doc_type

    def chunk(self, text: str, source: str) -> List[Chunk]:
        sections = self._split_on_headers(text)
        raw_chunks = []
        current_section = ""

        for section_title, section_text in sections:
            if section_title:
                current_section = section_title

            # Split large sections further
            if len(section_text) > self._max_chars:
                sub_chunks = self._split_by_size(section_text, self._max_chars)
            else:
                sub_chunks = [section_text]

            for sc in sub_chunks:
                if sc.strip():
                    raw_chunks.append((current_section, sc.strip()))

        # Apply overlap
        overlapped = self._apply_overlap(raw_chunks)

        # Build Chunk objects
        chunks = []
        for i, (parent, text_block) in enumerate(overlapped):
            chunk_id = _generate_chunk_id(source, i, text_block)
            chunks.append(Chunk(
                text=text_block,
                chunk_id=chunk_id,
                source=source,
                parent_section=parent,
                chunk_index=i,
                token_count=_estimate_tokens(text_block),
                metadata={"doc_type": self._doc_type},
            ))

        return _link_chunks(chunks)

    def _split_on_headers(self, text: str) -> List[tuple]:
        """Split text into (header, body) pairs."""
        pattern = re.compile(r"^(#{2,3}\s+.+)$", re.MULTILINE)
        parts = pattern.split(text)

        sections = []
        current_header = ""

        i = 0
        while i < len(parts):
            part = parts[i]
            if pattern.match(part):
                current_header = part.strip()
                i += 1
                if i < len(parts):
                    sections.append((current_header, parts[i]))
                    i += 1
            else:
                if part.strip():
                    sections.append((current_header, part))
                i += 1

        return sections

    def _split_by_size(self, text: str, max_chars: int) -> List[str]:
        """Split text by paragraphs, respecting max_chars."""
        paragraphs = text.split("\n\n")
        chunks = []
        current = ""

        for para in paragraphs:
            if len(current) + len(para) + 2 > max_chars and current:
                chunks.append(current)
                current = para
            else:
                current = current + "\n\n" + para if current else para

        if current.strip():
            chunks.append(current)

        return chunks

    def _apply_overlap(self, chunks: List[tuple]) -> List[tuple]:
        """Prepend the tail of the previous chunk to the next chunk."""
        if not self._overlap or len(chunks) <= 1:
            return chunks

        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            prev_text = chunks[i - 1][1]
            overlap_text = prev_text[-self._overlap:] if len(prev_text) > self._overlap else prev_text
            section, text = chunks[i]
            overlapped.append((section, f"...{overlap_text}\n\n{text}"))

        return overlapped


class SensorSchemaChunker(BaseChunker):
    """
    Creates one chunk per sensor from structured sensor documentation.
    Parses sensor blocks that follow the pattern:
        Sensor: <name>
        Subsystem: <subsystem>
        Unit: <unit>
        ...
    """

    def chunk(self, text: str, source: str) -> List[Chunk]:
        # Split on "Sensor:" blocks
        blocks = re.split(r"(?=^Sensor:\s)", text, flags=re.MULTILINE)

        chunks = []
        for i, block in enumerate(blocks):
            block = block.strip()
            if not block or not block.startswith("Sensor:"):
                continue

            # Extract sensor name from first line
            first_line = block.split("\n")[0]
            sensor_name = first_line.replace("Sensor:", "").strip()

            # Extract subsystem
            subsystem_match = re.search(r"Subsystem:\s*(\w+)", block)
            subsystem = subsystem_match.group(1) if subsystem_match else "UNKNOWN"

            chunk_id = _generate_chunk_id(source, i, block)
            chunks.append(Chunk(
                text=block,
                chunk_id=chunk_id,
                source=source,
                parent_section=f"Sensor: {sensor_name}",
                chunk_index=i,
                token_count=_estimate_tokens(block),
                metadata={
                    "doc_type": "sensor_doc",
                    "sensor_name": sensor_name,
                    "subsystem": subsystem,
                },
            ))

        return _link_chunks(chunks)


class ProcedureChunker(BaseChunker):
    """
    Splits procedure documents into one chunk per anomaly procedure block.
    Procedure blocks are delimited by level-2 or level-3 markdown headers
    that contain anomaly IDs (e.g., "## PWR-001 — Grid Undervoltage").
    """

    _ANOMALY_ID_PATTERN = re.compile(
        r"(PWR-\d{3}|THERM-\d{3}|IT-\d{3}|ENV-\d{3}|CASC-\d{3})"
    )

    def chunk(self, text: str, source: str) -> List[Chunk]:
        # Split on ## headers
        sections = re.split(r"(?=^#{2,3}\s)", text, flags=re.MULTILINE)

        chunks = []
        for i, section in enumerate(sections):
            section = section.strip()
            if not section:
                continue

            # Extract header
            header_match = re.match(r"^(#{2,3}\s+.+)", section)
            header = header_match.group(1).strip() if header_match else ""

            # Try to extract anomaly ID
            id_match = self._ANOMALY_ID_PATTERN.search(header)
            anomaly_id = id_match.group(1) if id_match else ""

            chunk_id = _generate_chunk_id(source, i, section)
            chunks.append(Chunk(
                text=section,
                chunk_id=chunk_id,
                source=source,
                parent_section=header,
                chunk_index=i,
                token_count=_estimate_tokens(section),
                metadata={
                    "doc_type": "procedure",
                    "anomaly_id": anomaly_id,
                },
            ))

        return _link_chunks(chunks)


class RecursiveCharacterChunker(BaseChunker):
    """
    Fallback chunker: recursively splits text by paragraphs, then sentences,
    then characters, until each chunk fits within max_chars.

    Used for unstructured documents that don't match any specialized strategy.
    """

    def __init__(
        self,
        max_chars: int = 1500,
        chunk_overlap: int = 200,
        separators: Optional[List[str]] = None,
    ):
        self._max_chars = max_chars
        self._overlap = chunk_overlap
        self._separators = separators or ["\n\n", "\n", ". ", " ", ""]

    def chunk(self, text: str, source: str) -> List[Chunk]:
        raw_chunks = self._recursive_split(text, self._separators)

        # Merge small chunks and apply overlap
        merged = self._merge_small(raw_chunks)

        chunks = []
        for i, block in enumerate(merged):
            chunk_id = _generate_chunk_id(source, i, block)
            chunks.append(Chunk(
                text=block,
                chunk_id=chunk_id,
                source=source,
                parent_section="",
                chunk_index=i,
                token_count=_estimate_tokens(block),
                metadata={"doc_type": "text"},
            ))

        return _link_chunks(chunks)

    def _recursive_split(self, text: str, separators: List[str]) -> List[str]:
        """Recursively split text using progressively finer separators."""
        if not text.strip():
            return []

        if len(text) <= self._max_chars:
            return [text.strip()]

        if not separators:
            # Last resort: hard character split
            return [
                text[i:i + self._max_chars]
                for i in range(0, len(text), self._max_chars - self._overlap)
            ]

        sep = separators[0]
        remaining_seps = separators[1:]

        if sep:
            parts = text.split(sep)
        else:
            parts = list(text)

        result = []
        current = ""

        for part in parts:
            candidate = current + sep + part if current else part
            if len(candidate) <= self._max_chars:
                current = candidate
            else:
                if current:
                    result.append(current.strip())
                # If single part is too big, split it recursively
                if len(part) > self._max_chars:
                    result.extend(self._recursive_split(part, remaining_seps))
                    current = ""
                else:
                    current = part

        if current.strip():
            result.append(current.strip())

        return result

    def _merge_small(self, chunks: List[str], min_size: int = 100) -> List[str]:
        """Merge chunks that are too small to be useful."""
        if not chunks:
            return []

        merged = [chunks[0]]
        for chunk in chunks[1:]:
            if len(merged[-1]) < min_size and len(merged[-1]) + len(chunk) <= self._max_chars:
                merged[-1] = merged[-1] + "\n\n" + chunk
            else:
                merged.append(chunk)

        return merged


class EventChunker(BaseChunker):
    """
    Formats anomaly event data into rich text chunks for embedding.
    Designed for real-time event indexing (called when new anomalies are detected).
    """

    def chunk(self, text: str, source: str) -> List[Chunk]:
        """
        Each 'text' is expected to be a pre-formatted event description.
        Wraps it in a single Chunk with event-specific metadata.
        """
        chunk_id = _generate_chunk_id(source, 0, text)
        chunk = Chunk(
            text=text,
            chunk_id=chunk_id,
            source=source,
            parent_section="Anomaly Event",
            chunk_index=0,
            total_chunks=1,
            token_count=_estimate_tokens(text),
            metadata={"doc_type": "event"},
        )
        return [chunk]

    @staticmethod
    def format_event(
        anomaly_id: str,
        anomaly_name: str,
        subsystem: str,
        severity: int,
        confidence: float,
        timestamp: str,
        explanation: str,
        contributing_sensors: List[str],
    ) -> str:
        """
        Format a raw anomaly event into a text block suitable for embedding.

        This produces the text that gets passed to chunk().
        """
        return (
            f"Anomaly Event: {anomaly_id} — {anomaly_name}\n"
            f"Subsystem: {subsystem} | Severity: {severity} | Confidence: {confidence:.0%}\n"
            f"Time: {timestamp}\n"
            f"Contributing sensors: {', '.join(contributing_sensors)}\n"
            f"Explanation: {explanation}"
        )
