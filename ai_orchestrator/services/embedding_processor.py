import logging
import math
import re
import time
from typing import List, Dict, Any, Optional
from django.conf import settings
from django.db import connection, transaction
from django.contrib.postgres.search import SearchVector
from django.db.models import Count
from .lexical_ranking import lexical_candidates
from django.utils import timezone
from langchain_text_splitters import RecursiveCharacterTextSplitter
from ..models import DealRetrievalProfile, DocumentChunk
from .runtime import AIRuntimeService
from deals.models import Deal, DealDocument, FolderAnalysisDocument
from deals.services.document_artifacts import DocumentArtifactService
from microsoft.models import Email
try:
    from .llm_providers import VLLMProviderService as BaseEmbeddingTransport
except ImportError:
    from .llm_providers import OllamaProviderService as BaseEmbeddingTransport

try:
    from .llm_providers import EmbeddingProviderService, RerankerProviderService
except ImportError:
    # Fall back to the shared provider transport if the dedicated providers are
    # unavailable in the deployed image.
    EmbeddingProviderService = BaseEmbeddingTransport

    class RerankerProviderService:
        def rerank(self, *, model: str, query: str, documents: list[str], timeout: int | None = None) -> list[dict[str, Any]]:
            return []

logger = logging.getLogger(__name__)

class EmbeddingService:
    """
    Service for chunking text, generating embeddings, and semantic retrieval.
    Requires PostgreSQL with pgvector for retrieval.
    """

    RETRIEVAL_SOURCE_TYPES = ("document", "analysis_document", "deal_summary", "extracted_source", "meeting_note")

    def __init__(self):
        self.provider = EmbeddingProviderService()
        self.reranker = RerankerProviderService()
        self.model_name = AIRuntimeService.get_embedding_model()
        self.reranker_model = AIRuntimeService.get_reranker_model()
        self._last_embedding_error = ""
        self.chunk_size = 1000
        self.chunk_overlap = 150
        self.is_sqlite = connection.vendor == 'sqlite'
        if connection.vendor != 'postgresql':
            raise RuntimeError("EmbeddingService requires PostgreSQL with pgvector; SQLite retrieval is no longer supported.")
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )

    def _get_embedding(self, text: str) -> Optional[List[float]]:
        self._last_embedding_error = ""
        timeout = getattr(self.provider, "timeout", 30)
        for attempt in range(2):
            try:
                val = self.provider.embed(model=self.model_name, text=text, timeout=timeout)
                if (val and len(val) == DocumentChunk._meta.get_field("embedding").dimensions
                        and all(math.isfinite(x) for x in val) and any(val)):
                    return val
                self._last_embedding_error = "Empty, incompatible or non-finite embedding vector."
            except Exception as e:
                self._last_embedding_error = str(e)
                logger.warning("Error generating embedding on attempt %s: %s", attempt + 1, self._last_embedding_error)
            if attempt == 0:
                time.sleep(0.5)
        return None

    def is_embedding_available(self, *, timeout: int = 5) -> bool:
        if not self.model_name:
            self._last_embedding_error = "Embedding model is not configured."
            return False
        try:
            embedding = self.provider.embed(model=self.model_name, text="embedding health check", timeout=timeout)
            if embedding:
                self._last_embedding_error = ""
                return True
            self._last_embedding_error = "Embedding provider returned an empty vector."
            return False
        except Exception as exc:
            self._last_embedding_error = str(exc)
            logger.warning("Embedding provider unavailable; skipping embedding step: %s", self._last_embedding_error)
            return False

    @staticmethod
    def _normalize_query_text(query: str) -> str:
        text = str(query or "").strip()
        if not text:
            return ""
        text = re.sub(r"\s+", " ", text)
        text = text.replace("|", " ")
        return text.strip()

    @staticmethod
    def _embedding_dimensions(embedding: Optional[List[float]]) -> Optional[int]:
        return len(embedding) if embedding else None

    def _retrievable_chunk_queryset(self):
        return (
            DocumentChunk.objects.exclude(content="")
            .filter(source_type__in=self.RETRIEVAL_SOURCE_TYPES)
        )

    def _chunk_context_header(
        self,
        *,
        deal: Deal | None,
        source_type: str,
        source_id: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        metadata = metadata or {}
        source_title = (
            metadata.get("title")
            or metadata.get("filename")
            or metadata.get("company_name")
            or metadata.get("document_name")
            or ""
        )
        document_type = metadata.get("document_type") or metadata.get("doc_type") or metadata.get("type") or ""
        chunk_kind = metadata.get("chunk_kind") or ""
        parts = [
            f"Deal: {deal.title}" if deal and deal.title else "",
            f"Source Title: {source_title}" if source_title else "",
            f"Source Type: {source_type}" if source_type else "",
            f"Source ID: {source_id}" if source_id else "",
            f"Document Type: {document_type}" if document_type else "",
            f"Chunk Kind: {chunk_kind}" if chunk_kind else "",
            *(f"{key}: {metadata[key]}" for key in (
                "sheet_name", "cell_range", "page", "section_path", "period", "units", "row_context"
            ) if metadata.get(key) is not None),
        ]
        return " | ".join(part for part in parts if part)

    def _contextual_chunk_text(
        self,
        *,
        content: str,
        deal: Deal | None,
        source_type: str,
        source_id: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        header = self._chunk_context_header(
            deal=deal,
            source_type=source_type,
            source_id=source_id,
            metadata=metadata,
        )
        content = str(content or "").strip()
        if header and content:
            return f"{header}\n\nContent: {content}"
        return content or header

    def _refresh_search_vectors(self, chunks: list[DocumentChunk]) -> None:
        chunk_ids = [chunk.id for chunk in chunks if getattr(chunk, "id", None)]
        if not chunk_ids:
            return
        DocumentChunk.objects.filter(id__in=chunk_ids).update(
            search_vector=SearchVector("search_text", config="english")
        )

    @staticmethod
    def _stringify(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, (int, float, bool)):
            return str(value)
        if isinstance(value, list):
            parts = [EmbeddingService._stringify(item) for item in value]
            return ", ".join(part for part in parts if part)
        if isinstance(value, dict):
            parts = []
            for key, item in value.items():
                rendered = EmbeddingService._stringify(item)
                if rendered:
                    parts.append(f"{key}: {rendered}")
            return "; ".join(parts)
        return str(value).strip()

    @staticmethod
    def _trim_text(value: Any, limit: int = 1200) -> str:
        text = EmbeddingService._stringify(value)
        if len(text) <= limit:
            return text
        return text[:limit].rstrip() + "..."

    def _profile_lines_from_metrics(self, metrics: Any) -> list[str]:
        if not metrics:
            return []
        lines: list[str] = []
        if isinstance(metrics, dict):
            for key, value in list(metrics.items())[:15]:
                rendered = self._trim_text(value, limit=180)
                if rendered:
                    lines.append(f"{key}: {rendered}")
            return lines
        if isinstance(metrics, list):
            for item in metrics[:15]:
                rendered = self._trim_text(item, limit=220)
                if rendered:
                    lines.append(rendered)
            return lines
        rendered = self._trim_text(metrics, limit=600)
        return [rendered] if rendered else []

    def build_deal_profile_text(self, deal: Deal) -> str:
        current_analysis = deal.current_analysis or {}
        canonical_snapshot = current_analysis.get("canonical_snapshot") if isinstance(current_analysis, dict) else {}
        deal_model_data = current_analysis.get("deal_model_data") if isinstance(current_analysis, dict) else {}
        if not isinstance(deal_model_data, dict):
            deal_model_data = {}

        snapshot_model_data = canonical_snapshot.get("deal_model_data") if isinstance(canonical_snapshot, dict) else {}
        if not isinstance(snapshot_model_data, dict):
            snapshot_model_data = {}

        merged_model_data = {**snapshot_model_data, **deal_model_data}
        metrics_blob = (
            merged_model_data.get("metrics")
            or current_analysis.get("metrics")
            or canonical_snapshot.get("metrics")
            or []
        ) if isinstance(current_analysis, dict) else []
        risks_blob = (
            current_analysis.get("risks")
            or merged_model_data.get("risks")
            or canonical_snapshot.get("risks")
            or []
        ) if isinstance(current_analysis, dict) else []

        documents = list(
            deal.documents.order_by("-created_at").values(
                "title",
                "document_type",
                "is_indexed",
                "normalized_text",
                "reasoning",
                "key_metrics_json",
            )[:30]
        )
        indexed_docs = [doc for doc in documents if doc.get("is_indexed")]
        doc_titles = [doc.get("title") for doc in documents if doc.get("title")]
        doc_type_counts = list(
            deal.documents.values("document_type").annotate(count=Count("id")).order_by("-count", "document_type")[:10]
        )

        chunk_samples = list(
            self._retrievable_chunk_queryset()
            .filter(deal=deal)
            .values("content", "metadata")
            .order_by("-created_at")[:24]
        )
        chunk_lines: list[str] = []
        seen_chunk_kinds: set[str] = set()
        for row in chunk_samples:
            metadata = row.get("metadata") or {}
            chunk_kind = str(metadata.get("chunk_kind") or "evidence")
            if chunk_kind in seen_chunk_kinds:
                continue
            preview = self._trim_text(row.get("content"), limit=320)
            if not preview:
                continue
            seen_chunk_kinds.add(chunk_kind)
            chunk_lines.append(f"{chunk_kind}: {preview}")
            if len(chunk_lines) >= 8:
                break

        document_text_samples: list[str] = []
        for doc in indexed_docs[:6]:
            title = doc.get("title") or "Untitled"
            normalized_text = self._trim_text(doc.get("normalized_text"), limit=300)
            reasoning = self._trim_text(doc.get("reasoning"), limit=220)
            metrics_lines = self._profile_lines_from_metrics(doc.get("key_metrics_json"))
            if normalized_text:
                document_text_samples.append(f"{title}: {normalized_text}")
            if reasoning:
                document_text_samples.append(f"{title} reasoning: {reasoning}")
            if metrics_lines:
                document_text_samples.append(f"{title} metrics: {' | '.join(metrics_lines[:4])}")
            if len(document_text_samples) >= 8:
                break

        sections = [
            "Deal Identity",
            f"Title: {deal.title or ''}",
            f"Industry: {deal.industry or ''}",
            f"Sector: {deal.sector or ''}",
            f"Geography: {', '.join(part for part in [deal.city, deal.state, deal.country] if part)}",
            f"Priority: {deal.priority or ''}",
            f"Deal Status: {deal.deal_status or ''}",
            f"Themes: {', '.join(deal.themes or []) if isinstance(deal.themes, list) else ''}",
            f"Female Led: {'yes' if deal.is_female_led else 'no'}",
            f"Management Meeting Complete: {'yes' if deal.management_meeting else 'no'}",
            "",
            "Commercial Summary",
            f"Funding Ask: {deal.funding_ask or ''}",
            f"Funding Ask For: {deal.funding_ask_for or ''}",
            f"Deal Summary: {self._trim_text(deal.deal_summary, limit=1500)}",
            f"Company Details: {self._trim_text(deal.company_details, limit=1200)}",
            f"Deal Details: {self._trim_text(deal.deal_details, limit=1200)}",
            f"Comments: {self._trim_text(deal.comments, limit=700)}",
            "",
            "Canonical Analysis",
            f"Analyst Report: {self._trim_text((canonical_snapshot or {}).get('analyst_report'), limit=1800)}",
            f"Business Description: {self._trim_text(merged_model_data.get('business_description') or merged_model_data.get('company_description'), limit=1000)}",
            f"Business Model: {self._trim_text(merged_model_data.get('business_model'), limit=800)}",
            f"Products And Services: {self._trim_text(merged_model_data.get('products') or merged_model_data.get('product_offering'), limit=800)}",
            f"Customers: {self._trim_text(merged_model_data.get('customers') or merged_model_data.get('customer_segment'), limit=800)}",
            f"Distribution: {self._trim_text(merged_model_data.get('distribution') or merged_model_data.get('channels'), limit=800)}",
            f"Geographic Presence: {self._trim_text(merged_model_data.get('geography') or merged_model_data.get('regions'), limit=600)}",
            f"Comparable Tags: {self._trim_text(merged_model_data.get('comparables') or merged_model_data.get('category_tags'), limit=600)}",
        ]

        metrics_lines = self._profile_lines_from_metrics(metrics_blob)
        if metrics_lines:
            sections.extend(["", "Key Metrics"] + metrics_lines[:15])

        rendered_risks = self._profile_lines_from_metrics(risks_blob)
        if rendered_risks:
            sections.extend(["", "Key Risks"] + rendered_risks[:10])

        if doc_type_counts or doc_titles:
            sections.append("")
            sections.append("Document Coverage")
            if doc_type_counts:
                sections.append(
                    "Document Types: " + ", ".join(
                        f"{row['document_type']} ({row['count']})" for row in doc_type_counts if row.get("document_type")
                    )
                )
            if doc_titles:
                sections.append("Document Titles: " + ", ".join(doc_titles[:20]))

        if document_text_samples:
            sections.extend(["", "Document Evidence"] + document_text_samples[:8])

        if chunk_lines:
            sections.extend(["", "Embedded Evidence"] + chunk_lines[:8])

        return "\n".join(part for part in sections if part).strip()

    def refresh_deal_profile(self, deal: Deal) -> bool:
        profile_text = self.build_deal_profile_text(deal)
        if len(profile_text.strip()) < 10:
            DealRetrievalProfile.objects.filter(deal=deal).delete()
            return False

        embedding = self._get_embedding(profile_text)
        profile, _ = DealRetrievalProfile.objects.update_or_create(
            deal=deal,
            defaults={
                "profile_text": profile_text,
                "embedding": embedding,
                "embedding_model": self.model_name,
                "embedding_dimensions": self._embedding_dimensions(embedding),
                "metadata": {
                    "title": deal.title,
                    "industry": deal.industry,
                    "sector": deal.sector,
                    "themes": deal.themes if isinstance(deal.themes, list) else [],
                },
                "indexed_at": timezone.now(),
            },
        )
        return bool(profile.profile_text)

    def chunk_and_embed(
        self,
        text: str,
        deal: Deal | None,
        source_type: str,
        source_id: str,
        metadata: Optional[Dict[str, Any]] = None,
        replace_existing: bool = False,
        audit_log=None,
    ) -> int:
        chunks = self._chunk_artifact_segment(
            text=text, base_metadata=metadata or {}, deal=deal, source_type=source_type,
            source_id=source_id, audit_log=audit_log,
        )
        if not chunks:
            return 0
        with transaction.atomic():
            previous = None
            if replace_existing:
                if deal is not None:
                    Deal.objects.select_for_update().only("pk").get(pk=deal.pk)
                previous = DocumentChunk.objects.filter(
                    source_type=source_type, source_id=source_id, deal=deal, audit_log=audit_log,
                )
            embedded = self._write_chunks(chunks, previous)
            return embedded if embedded == len(chunks) else 0

    def _write_chunks(self, chunks, previous=None):
        """Called inside the source lock. Readers see the prior or the complete text set."""
        if not chunks:
            return 0
        if previous is not None:
            # Reuse only identical inputs from the same model on a failed retry.
            missing = [chunk for chunk in chunks if chunk.embedding is None]
            if missing:
                vectors = dict(previous.filter(
                    embedding_model=self.model_name, embedding__isnull=False,
                ).values_list("search_text", "embedding"))
                for chunk in missing:
                    vector = vectors.get(chunk.search_text)
                    if vector is not None:
                        chunk.embedding = vector
                        chunk.embedding_dimensions = len(vector)
            previous.delete()
        DocumentChunk.objects.bulk_create(chunks)
        self._refresh_search_vectors(chunks)
        return sum(chunk.embedding is not None for chunk in chunks)

    def _chunk_artifact_segment(
        self,
        *,
        text: str,
        base_metadata: Dict[str, Any],
        deal: Deal | None,
        source_type: str,
        source_id: str,
        audit_log=None,
    ) -> list[DocumentChunk]:
        structured = base_metadata.get("chunk_kind") == "spreadsheet_cells"
        if not text or not text.strip() or (len(text.strip()) < 10 and not structured):
            return []
        # Spreadsheet bands are already bounded at cell boundaries. Never cut a
        # formula in half or detach an address from its cached value.
        split_texts = [text] if structured else self.text_splitter.split_text(text)
        total_chunks = len(split_texts)
        created: list[DocumentChunk] = []
        for i, chunk_text in enumerate(split_texts):
            chunk_metadata = dict(base_metadata)
            chunk_metadata.update({"chunk_index": i, "total_chunks": total_chunks})
            search_text = self._contextual_chunk_text(
                content=chunk_text,
                deal=deal,
                source_type=source_type,
                source_id=source_id,
                metadata=chunk_metadata,
            )
            embedding = self._get_embedding(search_text)
            if not embedding or len(embedding) != DocumentChunk._meta.get_field("embedding").dimensions:
                embedding = None
            created.append(
                DocumentChunk(
                    deal=deal,
                    audit_log=audit_log,
                    source_type=source_type,
                    source_id=source_id,
                    content=chunk_text,
                    search_text=search_text,
                    embedding=embedding,
                    embedding_model=self.model_name,
                    embedding_dimensions=self._embedding_dimensions(embedding),
                    indexed_at=timezone.now(),
                    metadata=chunk_metadata,
                )
            )
        return created

    @staticmethod
    def _is_numeric_query(query: str) -> bool:
        upper = query.upper()
        numeric_markers = (
            "ARR", "MRR", "EBITDA", "MARGIN", "REVENUE", "DEBT", "CAPEX",
            "WORKING CAPITAL", "CUSTOMER CONCENTRATION", "VALUATION",
            "GMV", "CAC", "LTV", "BURN", "RUNWAY", "INR", "USD", "CR", "LAKH",
        )
        return any(marker in upper for marker in numeric_markers) or any(ch.isdigit() for ch in query)

    @classmethod
    def _chunk_kind_priority(cls, chunk: DocumentChunk, *, numeric_query: bool) -> int:
        metadata = chunk.metadata or {}
        chunk_kind = metadata.get("chunk_kind")
        if numeric_query:
            priorities = {
                "spreadsheet_cells": 0,
                "spreadsheet_financial_statement_row": 0,
                "structured_range": 0,
                "metric": 1,
                "table_summary": 1,
                "risk": 2,
                "claim": 3,
                "normalized_text": 4,
            }
        else:
            priorities = {
                "risk": 0,
                "claim": 1,
                "normalized_text": 2,
                "metric": 3,
                "table_summary": 4,
            }
        return priorities.get(chunk_kind, 5)

    def _rerank_chunks(self, chunks: List[DocumentChunk], query: str, limit: int) -> List[DocumentChunk]:
        if self.reranker_model and chunks:
            reranked = self._model_rerank_chunks(chunks, query=query, limit=limit)
            if reranked:
                return reranked

        return self._fallback_rank(chunks, query, limit)

    @classmethod
    def _fallback_rank(cls, chunks, query, limit):
        numeric = cls._is_numeric_query(query)

        def order(chunk):
            priority = cls._chunk_kind_priority(chunk, numeric_query=numeric)
            score = getattr(chunk, "retrieval_rrf_score", None)
            if isinstance(score, (int, float)):
                return 0, -score, priority
            distance = getattr(chunk, "distance", None)
            return 1, priority, distance if isinstance(distance, (float, int)) else math.inf

        return cls._distinct_chunks(sorted(chunks, key=order), limit)

    @staticmethod
    def _distinct_chunks(chunks, limit):
        # Local chunk indices restart for every artifact family. Only collapse
        # repeat appearances of the same persisted row during ranking.
        seen = set()
        selected = []
        for chunk in chunks:
            key = getattr(chunk, "id", None) or id(chunk)
            if key not in seen:
                seen.add(key)
                selected.append(chunk)
        return selected[:max(0, limit)]

    @staticmethod
    def validated_scores(results, count):
        """Reject incomplete batches instead of silently dropping evidence."""
        scores = {}
        for item in results or []:
            if not isinstance(item, dict):
                return None
            index, score = item.get("index"), item.get("score")
            if type(index) is not int or not 0 <= index < count or index in scores:
                return None
            if type(score) not in (int, float) or not math.isfinite(score):
                return None
            scores[index] = float(score)
        return scores if len(scores) == count else None

    @classmethod
    def order_by_scores(cls, chunks, scores, limit):
        for index, chunk in enumerate(chunks):
            chunk.rerank_score = scores[index]
        return cls._distinct_chunks(sorted(chunks, key=lambda c: -c.rerank_score), limit)

    def _candidate_fetch_limit(self, limit: int) -> int:
        safe_limit = max(int(limit or 0), 1)
        if self.reranker_model:
            return min(max(safe_limit * 2, 24), 96)
        return safe_limit * 6

    def _model_rerank_chunks(self, chunks: List[DocumentChunk], *, query: str, limit: int) -> List[DocumentChunk]:
        try:
            results = self.reranker.rerank(
                model=self.reranker_model,
                query=query,
                documents=[getattr(chunk, "search_text", None) or chunk.content for chunk in chunks],
            )
        except Exception as exc:
            logger.warning("Reranker failed, falling back to heuristic ordering: %s", exc)
            return []

        scores = self.validated_scores(results, len(chunks))
        if scores is None:
            logger.warning("Incomplete or invalid reranker batch, retaining retrieval candidates")
            return []
        return self.order_by_scores(chunks, scores, limit)

    def vectorize_email(self, email: Email) -> bool:
        if not email.extracted_text or not email.deal: return False
        created_count = self.chunk_and_embed(
            text=email.extracted_text,
            deal=email.deal,
            source_type='email',
            source_id=str(email.id),
            metadata={"subject": email.subject, "from": email.from_email},
            replace_existing=True,
        )
        if created_count:
            email.is_indexed = True
            email.save(update_fields=['is_indexed'])
        return bool(created_count)

    def vectorize_deal(self, deal: Deal) -> bool:
        if not deal.deal_summary: return False
        created_count = self.chunk_and_embed(
            text=deal.deal_summary,
            deal=deal,
            source_type='deal_summary',
            source_id=str(deal.id),
            metadata={"title": deal.title},
            replace_existing=True,
        )
        if created_count:
            self.refresh_deal_profile(deal)
            deal.is_indexed = True
            deal.save(update_fields=['is_indexed'])
        return bool(created_count)

    def vectorize_meeting_note(self, note) -> bool:
        """Vectorizes meeting notes once their deal links have been saved."""
        text_parts = [
            f"Title: {note.title}" if note.title else "",
            f"Meeting Date: {note.meeting_at.isoformat()}" if note.meeting_at else "",
            f"Location: {note.location}" if note.location else "",
            f"Attendees: {note.attendees}" if note.attendees else "",
            f"Summary: {note.summary}" if note.summary else "",
            f"Notes: {note.body}" if note.body else "",
            f"Decisions: {note.decisions}" if note.decisions else "",
            f"Action Items: {note.action_items}" if note.action_items else "",
        ]
        text = "\n".join(part for part in text_parts if part).strip()

        DocumentChunk.objects.filter(source_type='meeting_note', source_id=str(note.id)).delete()

        if not text or len(text) < 10:
            note.is_indexed = False
            note.chunk_count = 0
            note.embedding_error = 'Meeting note text is too short to index.'
            note.save(update_fields=['is_indexed', 'chunk_count', 'embedding_error', 'updated_at'])
            return False

        deals = list(note.deals.all())
        targets = deals or [None]
        created_count = 0
        metadata = {
            "title": note.title,
            "source": note.source,
            "source_email_id": str(note.source_email_id) if note.source_email_id else None,
            "meeting_note_id": str(note.id),
            "meeting_at": note.meeting_at.isoformat() if note.meeting_at else None,
            "location": note.location,
            "attendees": note.attendees,
            "chunk_kind": "normalized_text",
        }
        for deal in targets:
            target_metadata = dict(metadata)
            if deal is not None:
                target_metadata.update({"deal_id": str(deal.id), "deal_title": deal.title})
            created_count += self.chunk_and_embed(
                text=text,
                deal=deal,
                source_type='meeting_note',
                source_id=str(note.id),
                metadata=target_metadata,
                replace_existing=False,
            )

        embedded_count = DocumentChunk.objects.filter(
            source_type='meeting_note',
            source_id=str(note.id),
            embedding__isnull=False,
        ).count()
        note.is_indexed = embedded_count > 0
        note.chunk_count = embedded_count
        if embedded_count:
            note.embedding_error = None
        elif created_count:
            detail = self._last_embedding_error or 'Check the embedding service.'
            note.embedding_error = f'Meeting note was saved, but embeddings were not created. {detail}'
        else:
            note.embedding_error = 'No meeting note chunks were created.'
        note.save(update_fields=['is_indexed', 'chunk_count', 'embedding_error', 'updated_at'])

        for deal in deals:
            self.refresh_deal_profile(deal)

        return bool(embedded_count)

    def vectorize_document(self, doc: DealDocument) -> bool:
        """Vectorizes a specific deal document artifact."""
        if not isinstance(doc, DealDocument):
            return False
        artifact = DocumentArtifactService.artifact_from_document(doc)
        if DocumentArtifactService.artifact_status(artifact) == DocumentArtifactService.STATUS_MISSING:
            return False

        success = self._index_document(doc, analysis=False)
        if success:
            self.refresh_deal_profile(doc.deal)
        return success

    def vectorize_analysis_document(self, doc: FolderAnalysisDocument) -> bool:
        if not isinstance(doc, FolderAnalysisDocument):
            return False
        artifact = DocumentArtifactService.artifact_from_analysis_document(doc)
        if DocumentArtifactService.artifact_status(artifact) == DocumentArtifactService.STATUS_MISSING:
            return False
        return self._index_document(doc, analysis=True)

    def _index_document(self, doc, *, analysis):
        source_type = "analysis_document" if analysis else "document"
        owner = {"audit_log": doc.audit_log} if analysis else {"deal": doc.deal}
        source = {"source_type": source_type, "source_id": str(doc.id), **owner}
        manifest = doc.extraction_manifest or {}
        common = {
            "title": doc.file_name if analysis else doc.title,
            "type": doc.document_type,
            "source_hash": manifest.get("content_sha256") or manifest.get("sha256"),
        }
        if analysis:
            common.update(analysis_document_id=str(doc.id), source_file_id=doc.source_file_id,
                          audit_log_id=str(doc.audit_log_id))
        else:
            common["document_id"] = str(doc.id)
        chunks = []
        for index, payload in enumerate(DocumentArtifactService.build_embedding_chunks(doc)):
            metadata = {**(payload.get("metadata") or {}), **common, "family_index": index}
            chunks.extend(self._chunk_artifact_segment(
                text=payload.get("text") or "", base_metadata=metadata,
                deal=None if analysis else doc.deal, audit_log=doc.audit_log if analysis else None,
                source_type=source_type, source_id=str(doc.id),
            ))
        # Never hold a row lock during inference. Reject work for a superseded file.
        with transaction.atomic():
            current = type(doc).objects.select_for_update().get(pk=doc.pk)
            fields = ["extraction_manifest", "normalized_text", "evidence_json", "document_type",
                      "key_metrics_json", "source_map_json", "table_json", "last_transcribed_at"]
            fields += (["audit_log_id", "source_file_id", "file_name", "raw_extracted_text"]
                       if analysis else ["deal_id", "onedrive_id", "title", "extracted_text"])
            if any(getattr(current, key) != getattr(doc, key) for key in fields):
                self._last_embedding_error = "Source changed during indexing. Retry the current version."
                return False
            if not chunks:
                self._last_embedding_error = "No usable chunks produced. Previous index retained."
                return False
            count = self._write_chunks(chunks, DocumentChunk.objects.filter(**source))
            doc.is_indexed = count == len(chunks)
            doc.chunking_status = "chunked" if doc.is_indexed else "failed"
            updates = ["is_indexed", "chunking_status"]
            if doc.is_indexed:
                doc.last_chunked_at = timezone.now()
                updates.append("last_chunked_at")
            else:
                self._last_embedding_error = f"Lexical index ready. {len(chunks)-count}/{len(chunks)} embeddings missing."
                logger.warning("%s %s", doc.pk, self._last_embedding_error)
            if analysis:
                doc.chunk_count = len(chunks)
                updates.append("chunk_count")
            doc.save(update_fields=updates)
        return doc.is_indexed

    def search_similar_chunks(self, query: str, deal: Deal, limit: int = 5) -> List[DocumentChunk]:
        """Hybrid dense vector + PostgreSQL full-text search for one deal."""
        normalized_query = self._normalize_query_text(query)
        if not normalized_query or limit <= 0:
            return []
        candidates = self._hybrid_chunk_candidates(
            normalized_query,
            limit=limit,
            deal_ids=[str(deal.id)],
        )
        return self._rerank_chunks(candidates, normalized_query, limit)

    def search_global_chunks(
        self,
        query: str,
        limit: int = 10,
        deal_ids: Optional[List[str]] = None,
        source_ids: Optional[List[str]] = None,
        *,
        rerank: bool = True,
        source_types: Optional[List[str]] = None,
        exclude_deal_ids: Optional[List[str]] = None,
    ) -> List[DocumentChunk]:
        """Global hybrid search, with optional cross-encoder reranking."""
        normalized_query = self._normalize_query_text(query)
        if not normalized_query or limit <= 0:
            return []
        candidates = self._hybrid_chunk_candidates(
            normalized_query,
            limit=limit,
            deal_ids=deal_ids,
            source_ids=source_ids,
            source_types=source_types,
            exclude_deal_ids=exclude_deal_ids,
            fetch_limit_override=limit if not rerank else None,
        )
        if not rerank:
            return candidates[:limit]
        return self._rerank_chunks(candidates, normalized_query, limit)

    def _hybrid_chunk_candidates(
        self,
        normalized_query: str,
        *,
        limit: int,
        deal_ids: Optional[List[str]] = None,
        source_ids: Optional[List[str]] = None,
        source_types: Optional[List[str]] = None,
        exclude_deal_ids: Optional[List[str]] = None,
        fetch_limit_override: int | None = None,
    ) -> List[DocumentChunk]:
        from pgvector.django import CosineDistance

        # None means unrestricted. An empty allowlist must never broaden a search.
        if any(scope is not None and not scope for scope in (deal_ids, source_ids, source_types)):
            return []
        fetch_limit = max(1, int(fetch_limit_override)) if fetch_limit_override else self._candidate_fetch_limit(limit)
        # Ranking happens in PostgreSQL. Do not send 1024-dimensional source
        # vectors or tsvectors back to the worker for every candidate.
        queryset = self._retrievable_chunk_queryset().defer(
            "embedding", "search_vector", "search_text",
        )
        if deal_ids:
            queryset = queryset.filter(deal_id__in=deal_ids)
        if source_ids:
            queryset = queryset.filter(source_id__in=source_ids)
        if source_types:
            queryset = queryset.filter(source_type__in=source_types)
        if exclude_deal_ids:
            queryset = queryset.exclude(deal_id__in=exclude_deal_ids)

        dense_candidates: list[DocumentChunk] = []
        query_embedding = self._get_embedding(normalized_query)
        if query_embedding and len(query_embedding) == DocumentChunk._meta.get_field("embedding").dimensions:
            dense = queryset.filter(embedding__isnull=False)
            if getattr(self, "model_name", None):
                dense = dense.filter(embedding_model=self.model_name)
            dense_candidates = list(
                dense.annotate(distance=CosineDistance('embedding', query_embedding))
                .order_by('distance')[:fetch_limit]
            )

        sparse_candidates = lexical_candidates(
            queryset, normalized_query, fetch_limit,
            use_bm25=(getattr(settings, "RAG_BM25_ENABLED", False) or (
                not dense_candidates and bool(deal_ids or source_ids)
                and getattr(settings, "RAG_LEXICAL_RESCUE", True)
            )),
        )
        return self._rrf_merge_chunks(dense_candidates, sparse_candidates, limit=fetch_limit)

    @staticmethod
    def _rrf_merge_chunks(
        dense_chunks: list[DocumentChunk],
        sparse_chunks: list[DocumentChunk],
        *,
        limit: int,
        k: int = 60,
    ) -> list[DocumentChunk]:
        scored: dict[str, dict[str, Any]] = {}

        def add_ranked(chunks: list[DocumentChunk], source: str) -> None:
            for rank, chunk in enumerate(chunks, start=1):
                chunk_id = str(chunk.id)
                item = scored.setdefault(chunk_id, {"chunk": chunk, "score": 0.0, "sources": set()})
                item["score"] += 1.0 / (k + rank)
                item["sources"].add(source)
                if source == "dense" and hasattr(chunk, "distance"):
                    setattr(item["chunk"], "distance", getattr(chunk, "distance"))
                if source == "sparse" and hasattr(chunk, "search_rank"):
                    setattr(item["chunk"], "search_rank", getattr(chunk, "search_rank"))
                    item["chunk"].lexical_relaxed = getattr(chunk, "lexical_relaxed", False)

        add_ranked(dense_chunks, "dense")
        add_ranked(sparse_chunks, "sparse")

        ordered = sorted(scored.values(), key=lambda item: item["score"], reverse=True)
        merged: list[DocumentChunk] = []
        for item in ordered[:limit]:
            chunk = item["chunk"]
            setattr(chunk, "retrieval_rrf_score", round(item["score"], 6))
            setattr(chunk, "retrieval_sources", sorted(item["sources"]))
            merged.append(chunk)
        return merged

    def search_deal_profiles(self, query: str, *, limit: int = 10, filters: Optional[Dict[str, Any]] = None) -> List[Deal]:
        filters = filters or {}
        normalized_query = self._normalize_query_text(query)
        queryset = Deal.objects.all()
        if "is_female_led" in filters:
            queryset = queryset.filter(is_female_led=filters["is_female_led"])
        if "management_meeting" in filters:
            queryset = queryset.filter(management_meeting=filters["management_meeting"])
        for field in ["title", "industry", "sector", "city", "priority", "deal_status"]:
            value = filters.get(field)
            if value:
                queryset = queryset.filter(**{f"{field}__icontains": str(value)})

        from pgvector.django import CosineDistance
        query_embedding = self._get_embedding(normalized_query)
        if not query_embedding:
            return []

        profiles = list(
            DealRetrievalProfile.objects.select_related("deal")
            .filter(deal__in=queryset, embedding_model=self.model_name, embedding__isnull=False)
            .annotate(distance=CosineDistance("embedding", query_embedding))
            .order_by("distance")[: limit * 2]
        )
        ordered: list[Deal] = []
        seen: set[str] = set()
        for profile in profiles:
            deal_id = str(profile.deal_id)
            if deal_id in seen:
                continue
            setattr(profile.deal, "retrieval_distance", getattr(profile, "distance", None))
            ordered.append(profile.deal)
            seen.add(deal_id)
            if len(ordered) >= limit:
                break
        return ordered
