"""
Knowledge Indexer — populates ChromaDB collections at startup using
pluggable chunking strategies.

Replaces the old free-function approach with a KnowledgeIndexer class
that uses strategy composition for document-type-specific chunking.
"""

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, List

from config.settings import (
    KNOWLEDGE_DIR,
    CHROMA_COLLECTION_SENSORS,
    CHROMA_COLLECTION_RULES,
    CHROMA_COLLECTION_PROCEDURES,
    ANOMALY_NAMES, ANOMALY_SUBSYSTEM,
)
from rag.knowledge_store import KnowledgeStore
from rag.chunking import (
    Chunk,
    MarkdownSectionChunker,
    SensorSchemaChunker,
    ProcedureChunker,
    RecursiveCharacterChunker,
    EventChunker,
)
from rag.base import BaseChunker
from config.logging_config import get_logger

logger = get_logger("rag.indexer")


@dataclass
class IndexingReport:
    """Summary of an indexing run."""
    documents_indexed: int = 0
    chunks_created: int = 0
    collections_updated: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def __str__(self) -> str:
        return (
            f"IndexingReport: {self.documents_indexed} docs, "
            f"{self.chunks_created} chunks, "
            f"collections={self.collections_updated}, "
            f"errors={len(self.errors)}"
        )


class KnowledgeIndexer:
    """
    Indexes knowledge documents into ChromaDB using pluggable chunking strategies.

    Each document type is mapped to a specific chunking strategy:
      - sensor_schemas.md → SensorSchemaChunker (but we also index structured sensor data)
      - anomaly_catalog.md → MarkdownSectionChunker
      - procedures.md → ProcedureChunker
      - (fallback) → RecursiveCharacterChunker

    Usage:
        indexer = KnowledgeIndexer(store)
        report = await indexer.index_all()
    """

    def __init__(
        self,
        store: KnowledgeStore,
        strategies: Optional[Dict[str, BaseChunker]] = None,
    ):
        """
        Args:
            store: KnowledgeStore instance for ChromaDB access.
            strategies: Optional override for chunking strategies.
                        Keys are strategy identifiers, values are BaseChunker instances.
        """
        self._store = store
        self._strategies = strategies or self._default_strategies()

    @staticmethod
    def _default_strategies() -> Dict[str, BaseChunker]:
        """Create the default set of chunking strategies."""
        return {
            "markdown": MarkdownSectionChunker(
                max_chars=1500,
                chunk_overlap=200,
                doc_type="markdown",
            ),
            "sensor": SensorSchemaChunker(),
            "procedure": ProcedureChunker(),
            "recursive": RecursiveCharacterChunker(
                max_chars=1500,
                chunk_overlap=200,
            ),
            "event": EventChunker(),
        }

    async def index_all(self) -> IndexingReport:
        """
        Run all indexing steps. Called at startup.

        Returns:
            IndexingReport with summary statistics.
        """
        report = IndexingReport()
        logger.info("Starting full knowledge indexing ...")

        # 1. Index static knowledge documents
        await self._index_knowledge_documents(report)

        # 2. Index structured sensor schemas
        await self._index_sensor_schemas(report)

        # 3. Index anomaly catalog
        await self._index_anomaly_catalog(report)

        stats = self._store.get_stats()
        logger.info(f"Indexing complete. Collections: {stats}")
        logger.info(str(report))

        return report

    async def index_document(
        self,
        filepath: Path,
        collection_name: str,
        strategy_key: str = "markdown",
    ) -> int:
        """
        Index a single document using the specified strategy.

        Args:
            filepath: Path to the document file.
            collection_name: Target ChromaDB collection.
            strategy_key: Which chunking strategy to use.

        Returns:
            Number of chunks created.
        """
        if not filepath.exists():
            logger.warning(f"File not found: {filepath}")
            return 0

        strategy = self._strategies.get(strategy_key)
        if strategy is None:
            strategy = self._strategies["recursive"]  # Fallback

        text = filepath.read_text(encoding="utf-8")
        chunks = strategy.chunk(text, source=filepath.name)

        if not chunks:
            return 0

        documents = [c.text for c in chunks]
        ids = [c.chunk_id for c in chunks]
        metadatas = [c.to_chroma_metadata() for c in chunks]

        await self._store.add(
            collection_name=collection_name,
            documents=documents,
            ids=ids,
            metadatas=metadatas,
        )

        logger.info(f"Indexed {len(chunks)} chunks from "
                    f"{filepath.name} → {collection_name} (strategy: {strategy_key})")
        return len(chunks)

    async def _index_knowledge_documents(self, report: IndexingReport) -> None:
        """Index all static knowledge documents from the knowledge/ directory."""
        if not KNOWLEDGE_DIR.exists():
            logger.warning(f"Knowledge directory not found: {KNOWLEDGE_DIR}")
            return

        # Map filenames to (collection, strategy)
        doc_map = {
            "sensor_schemas.md": (CHROMA_COLLECTION_SENSORS, "markdown"),
            "anomaly_catalog.md": (CHROMA_COLLECTION_RULES, "markdown"),
            "procedures.md": (CHROMA_COLLECTION_PROCEDURES, "procedure"),
        }

        for filename, (collection_name, strategy_key) in doc_map.items():
            filepath = KNOWLEDGE_DIR / filename
            try:
                count = await self.index_document(filepath, collection_name, strategy_key)
                if count > 0:
                    report.documents_indexed += 1
                    report.chunks_created += count
                    if collection_name not in report.collections_updated:
                        report.collections_updated.append(collection_name)
            except Exception as e:
                error_msg = f"Error indexing {filename}: {e}"
                logger.error(error_msg)
                report.errors.append(error_msg)

    async def _index_sensor_schemas(self, report: IndexingReport) -> None:
        """
        Index per-sensor documentation into the sensor_docs collection.
        Each sensor gets its own structured chunk.
        """
        sensor_info = {
            "pwr_utility_voltage_v": ("POWER", "V", "~400V", "Incoming utility grid voltage"),
            "pwr_ats_state_mode": ("POWER", "mode", "0", "ATS state: 0=normal, 1=transfer, 2=battery"),
            "pwr_ups_load_pct": ("POWER", "%", "~40-60%", "UPS load as percentage of capacity"),
            "pwr_ups_battery_soc": ("POWER", "%", "~100%", "UPS battery state of charge"),
            "pwr_ups_runtime_remaining_min": ("POWER", "min", "~15min", "Estimated UPS runtime remaining"),
            "pwr_rack_draw_kw": ("POWER", "kW", "~5.9kW", "Total rack power draw"),
            "pwr_total_facility_kw": ("POWER", "kW", "~12kW", "Total facility power consumption"),
            "pwr_pdu_phase_a_current_a": ("POWER", "A", "~33A", "PDU phase A current"),
            "pwr_pdu_phase_b_current_a": ("POWER", "A", "~33A", "PDU phase B current"),
            "pwr_pdu_phase_c_current_a": ("POWER", "A", "~33A", "PDU phase C current"),
            "env_cold_aisle_temp_c": ("THERMAL", "°C", "18-22°C", "Cold aisle temperature"),
            "env_hot_aisle_temp_c": ("THERMAL", "°C", "30-36°C", "Hot aisle temperature"),
            "env_ambient_humidity_pct": ("THERMAL", "% RH", "40-55%", "Ambient relative humidity"),
            "env_dew_point_c": ("THERMAL", "°C", "10-14°C", "Dew point temperature"),
            "mech_crac_fan_speed_rpm": ("THERMAL", "RPM", "~1100", "CRAC fan speed"),
            "mech_chilled_water_flow_gpm": ("THERMAL", "GPM", "~100", "Chilled water flow rate"),
            "mech_chw_supply_temp_c": ("THERMAL", "°C", "7-10°C", "Chilled water supply temperature"),
            "mech_chw_return_temp_c": ("THERMAL", "°C", "14-18°C", "Chilled water return temperature"),
            "mech_chw_delta_t_c": ("THERMAL", "°C", "6-8°C", "Chilled water delta-T (return - supply)"),
            "env_leak_detection_zone_a": ("ENVIRONMENTAL", "bool", "0 (dry)", "Water leak sensor zone A"),
            "env_leak_detection_zone_b": ("ENVIRONMENTAL", "bool", "0 (dry)", "Water leak sensor zone B"),
            "env_vesda_smoke_ppm": ("ENVIRONMENTAL", "ppm", "<0.03", "VESDA smoke detection level"),
            "env_door_contact_mez": ("SECURITY", "bool", "0 (closed)", "Mezzanine door contact sensor"),
            "env_door_contact_whitespace": ("SECURITY", "bool", "0 (closed)", "White space door contact sensor"),
            "it_cpu_utilization_pct": ("IT", "%", "varies diurnal", "Average CPU utilization across racks"),
            "it_network_ingress_mbps": ("IT", "Mbps", "varies", "Network ingress traffic"),
            "it_network_egress_mbps": ("IT", "Mbps", "varies", "Network egress traffic"),
            "it_network_packet_loss_pct": ("IT", "%", "<0.1%", "Network packet loss rate"),
            "it_storage_io_mbps": ("IT", "Mbps", "varies", "Storage I/O throughput"),
        }

        docs, ids, metas = [], [], []
        for sensor_name, (subsystem, unit, normal_range, description) in sensor_info.items():
            doc = (
                f"Sensor: {sensor_name}\n"
                f"Subsystem: {subsystem}\n"
                f"Unit: {unit}\n"
                f"Normal range: {normal_range}\n"
                f"Description: {description}"
            )
            docs.append(doc)
            ids.append(f"sensor_{sensor_name}")
            metas.append({
                "sensor_name": sensor_name,
                "subsystem": subsystem,
                "type": "sensor_schema",
                "doc_type": "sensor_doc",
            })

        await self._store.add(
            collection_name=CHROMA_COLLECTION_SENSORS,
            documents=docs,
            ids=ids,
            metadatas=metas,
        )

        report.documents_indexed += 1
        report.chunks_created += len(docs)
        if CHROMA_COLLECTION_SENSORS not in report.collections_updated:
            report.collections_updated.append(CHROMA_COLLECTION_SENSORS)
        logger.info(f"Indexed {len(docs)} sensor schemas")

    async def _index_anomaly_catalog(self, report: IndexingReport) -> None:
        """Index all 18 anomaly types into the rules collection."""
        docs, ids, metas = [], [], []
        for anomaly_id, name in ANOMALY_NAMES.items():
            subsystem = ANOMALY_SUBSYSTEM.get(anomaly_id, "UNKNOWN")
            doc = (
                f"Anomaly Type: {anomaly_id} — {name}\n"
                f"Subsystem: {subsystem}\n"
                f"This anomaly type is part of the {subsystem} subsystem monitoring."
            )
            docs.append(doc)
            ids.append(f"anomaly_type_{anomaly_id}")
            metas.append({
                "anomaly_id": anomaly_id,
                "subsystem": subsystem,
                "type": "anomaly_type",
                "doc_type": "anomaly_rule",
            })

        await self._store.add(
            collection_name=CHROMA_COLLECTION_RULES,
            documents=docs,
            ids=ids,
            metadatas=metas,
        )

        report.documents_indexed += 1
        report.chunks_created += len(docs)
        if CHROMA_COLLECTION_RULES not in report.collections_updated:
            report.collections_updated.append(CHROMA_COLLECTION_RULES)
        logger.info(f"Indexed {len(docs)} anomaly types")


async def run_full_indexing(store: KnowledgeStore) -> IndexingReport:
    """
    Convenience function: create a KnowledgeIndexer and run all indexing.
    Called at startup from main.py.
    """
    indexer = KnowledgeIndexer(store)
    return await indexer.index_all()
