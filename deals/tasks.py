import logging
import json
import hashlib
import time
import os
import re
from difflib import SequenceMatcher
from concurrent.futures import ThreadPoolExecutor, as_completed
from celery import shared_task, chord, current_task
from django.conf import settings
from django.core.cache import cache
from django.db import transaction
from django.utils import timezone

from .models import (
    AnalysisKind,
    ChunkingStatus,
    Deal,
    DealAnalysis,
    DealDocument,
    DocumentType,
    ExtractionMode,
    FolderAnalysisDocument,
    InitialAnalysisStatus,
    TranscriptionStatus,
)
from .services.deal_creation import DealCreationService
from .services.document_artifacts import (
    DocumentArtifactCancelled,
    DocumentArtifactService,
    DocumentArtifactYielded,
)
from microsoft.services.graph_service import GraphAPIService
from ai_orchestrator.services.document_processor import DocumentProcessorService
from ai_orchestrator.services.embedding_processor import EmbeddingService
from ai_orchestrator.models import DocumentChunk
from ai_orchestrator.services.realtime import broadcast_audit_log_update, log_worker_event
from ai_orchestrator.services.runtime import AIRuntimeService
from ai_orchestrator.services.token_budget import ContextBudgetExceeded

logger = logging.getLogger(__name__)


@shared_task(bind=True, queue="high_priority")
def rewrite_analysis_section_async(
    self, *, deal_id: str, section_title: str, section_markdown: str,
    instruction: str, full_report: str, version, document_ids: list[str],
    audit_log_id: str,
    use_review_feedback: bool = True,
    rewrite_scope: str = 'section',
    selected_text: str = '',
):
    """Generate a reviewable section draft using its published IC prompt."""
    from django.core import signing
    from ai_orchestrator.models import AIAuditLog
    from deals.services.analysis_section_rewrite import AnalysisSectionRewriteService

    audit = AIAuditLog.objects.get(id=audit_log_id)
    log_worker_event(audit, f"Retrieving evidence for {section_title} rewrite.", status="PROCESSING")
    try:
        deal = Deal.objects.get(id=deal_id)
        rewrite_service = AnalysisSectionRewriteService()
        rewritten = rewrite_service.rewrite(
            deal=deal,
            section_title=section_title,
            section_markdown=section_markdown,
            instruction=instruction,
            full_report=full_report,
            version=version,
            document_ids=document_ids,
            audit_log_id=audit_log_id,
            celery_task_id=str(self.request.id),
            use_review_feedback=use_review_feedback,
            rewrite_scope=rewrite_scope,
            **({"selected_text": selected_text} if selected_text else {}),
        )
        selection_patch = (
            rewrite_service.selection_patch(full_report, section_title, selected_text, rewritten)
            if rewrite_scope == "selection" else None
        )
        confirmation_token = signing.dumps(
            {
                "deal_id": str(deal.id),
                "version": str(version or ""),
                "section_title": section_title,
                "report_sha256": hashlib.sha256(full_report.encode("utf-8")).hexdigest(),
                "section_markdown": rewritten,
                "audit_log_id": str(audit.pk),
                **({"selection_patch": selection_patch} if selection_patch else {}),
            },
            salt="analysis-section-rewrite",
            compress=True,
        )
        audit.refresh_from_db()
        audit.parsed_json = {
            'rewrite_scope': rewrite_scope,
            "section_title": section_title,
            "section_markdown": rewritten,
            "confirmation_token": confirmation_token,
            "report_sha256": hashlib.sha256(full_report.encode("utf-8")).hexdigest(),
        }
        audit.source_metadata = {**(audit.source_metadata or {}),
            'report_section': rewrite_service.published_section_title(section_title) or section_title,
            'report_validation_warnings': getattr(rewrite_service, 'validation_warnings', []),
            'report_section_outcome': 'draft_ready_with_gaps' if getattr(rewrite_service, 'validation_warnings', []) else 'draft_ready'}
        if rewrite_scope == 'financial_table':
            from deals.services.financial_table_rewrite import locate_main_financial_table
            table, _, _ = locate_main_financial_table(rewritten)
            references = re.split(r'^###\s+Citations\s*$', rewritten, maxsplit=1, flags=re.M)
            audit.parsed_json['table_markdown'] = table + ('\n\n### Citations\n\n' + references[1].strip() if len(references) == 2 else '')
            audit.parsed_json['calculation_warnings'] = getattr(rewrite_service, 'table_calculation_warnings', '')
            audit.source_metadata = {**(audit.source_metadata or {}),
                'calculation_corrections': getattr(rewrite_service, 'calculation_corrections', [])}
        audit.is_success = True
        audit.completed_at = timezone.now()
        audit.save(update_fields=["parsed_json", "is_success", "completed_at", "source_metadata"])
        log_worker_event(audit, "Section rewrite preview is ready for review.", status="COMPLETED", event_type="terminal", done=True)
        return {"audit_log_id": str(audit.id)}
    except Exception as exc:
        audit.refresh_from_db()
        audit.status = "FAILED"
        audit.is_success = False
        audit.error_message = str(exc)[:2000]
        audit.completed_at = timezone.now()
        audit.save(update_fields=["status", "is_success", "error_message", "completed_at"])
        log_worker_event(audit, "Section rewrite failed.", event_type="terminal", done=True)
        raise


def _record_document_extraction_audit(doc, extraction: dict, *, parent_audit_id: str, celery_task_id: str) -> None:
    """Persist one extraction result per Celery delivery without storing document text."""
    from ai_orchestrator.models import AIAuditLog

    transcription_status = str(extraction.get("transcription_status") or "failed")
    succeeded = bool((extraction.get("normalized_text") or extraction.get("text") or "").strip())
    mode = str(extraction.get("mode") or "document_extraction")
    error = str(extraction.get("error") or "").strip() or (
        None if succeeded else "Document extraction produced no readable content."
    )
    defaults = {
        "context_label": f"Document Extraction: {doc.title}",
        "model_provider": "docproc" if mode == "docproc_remote" else "backend",
        "model_used": mode,
        "system_prompt": "Extract readable text and structured source data from the document.",
        "user_prompt": doc.title,
        "raw_response": "",
        "parsed_json": {
            "transcription_status": transcription_status,
            "extraction_mode": mode,
            "quality_flags": extraction.get("quality_flags") or [],
            "render_metadata": extraction.get("render_metadata") or {},
        },
        "source_metadata": {
            "vdr_parent_audit_id": str(parent_audit_id or ""),
            "workflow_stage": "document_extraction",
            "document_id": str(doc.id),
            "document_title": doc.title,
            "deal_id": str(doc.deal_id),
        },
        "status": "COMPLETED" if succeeded else "FAILED",
        "is_success": succeeded,
        "error_message": error,
        "completed_at": timezone.now(),
    }
    audit, _ = AIAuditLog.objects.update_or_create(
        source_type="document_extraction",
        source_id=str(doc.id),
        celery_task_id=celery_task_id,
        defaults=defaults,
    )
    broadcast_audit_log_update(audit, event_type="terminal", done=True)


def _document_retry_queue(request, *, durable_delivery: bool) -> str:
    """Keep document retries on their original non-interactive queue."""
    delivery_info = getattr(request, "delivery_info", None)
    routing_key = delivery_info.get("routing_key") if isinstance(delivery_info, dict) else None
    if routing_key in {"low_priority", "vdr_work"}:
        return routing_key
    return "vdr_work" if durable_delivery else "low_priority"


@shared_task
def process_manual_document(document_id):
    """Enrich persisted native text with Gemma; no docproc, vision or embeddings."""
    from .services.manual_document import ManualDocumentEvidenceService, source_segments

    doc = DealDocument.objects.get(id=document_id)
    original = doc.extracted_text or ""
    initial = doc.evidence_json or {}
    try:
        artifact = ManualDocumentEvidenceService().build(original, doc.title, initial.get("quality_flags"))
        with transaction.atomic():
            doc = DealDocument.objects.select_for_update().get(id=document_id)
            doc.evidence_json = artifact
            doc.source_map_json = artifact["source_map"]
            doc.table_json = artifact["table_definitions"]
            doc.key_metrics_json = artifact["metrics"]
            doc.is_ai_analyzed = True
            suggested_type = artifact.get("document_type") or artifact.get("document_type_suggestion", {}).get("display_label")
            if suggested_type:
                from .models import DocumentType
                label_to_type = {
                    "Financial Model": DocumentType.FINANCIALS,
                    "Pitch Deck": DocumentType.PITCH_DECK,
                    "Information Memorandum": DocumentType.MEMO,
                    "Legal Document": DocumentType.LEGAL,
                }
                if suggested_type in label_to_type and doc.document_type == DocumentType.OTHER:
                    doc.document_type = label_to_type[suggested_type]
            DocumentChunk.objects.filter(deal=doc.deal, source_type="document", source_id=str(doc.id)).delete()
            chunks = [DocumentChunk(
                deal=doc.deal, source_type="document", source_id=str(doc.id),
                content=part["text"], search_text=part["text"],
                metadata={"title": doc.title, "document_id": str(doc.id), "chunk_kind": "normalized_text", "indexing_mode": "text_only", "start": part["start"], "end": part["end"]},
            ) for part in source_segments(original, size=2400, overlap=200)]
            DocumentChunk.objects.bulk_create(chunks)
            from django.contrib.postgres.search import SearchVector
            DocumentChunk.objects.filter(pk__in=[chunk.pk for chunk in chunks]).update(
                search_vector=SearchVector("search_text", config="english")
            )
            doc.is_indexed = bool(chunks)
            doc.chunking_status = "chunked" if chunks else "failed"
            doc.last_chunked_at = timezone.now()
            doc.save(update_fields=["evidence_json", "source_map_json", "table_json", "key_metrics_json", "normalized_text", "document_type", "is_indexed", "chunking_status", "last_chunked_at", "is_ai_analyzed"])
            _sync_deal_extracted_text_for_documents(doc.deal, [doc])
        return {"status": artifact["upload_processing_status"], "document_id": str(doc.id)}
    except Exception:
        initial["upload_processing_status"] = "failed"
        initial["quality_flags"] = [*initial.get("quality_flags", []), "Evidence processing failed; original text retained."]
        DealDocument.objects.filter(id=document_id).update(evidence_json=initial, chunking_status="failed")
        raise

VDR_DOCUMENT_LIMIT = 50
SUPPORTED_ANALYSIS_EXTENSIONS = set(DocumentProcessorService.SUPPORTED_EXTENSIONS)


def _is_supported_analysis_file(file_info: dict) -> bool:
    name = str(file_info.get("name") or "").lower()
    return any(name.endswith(ext) for ext in SUPPORTED_ANALYSIS_EXTENSIONS)


def _select_folder_analysis_files(file_tree: list[dict], limit: int = VDR_DOCUMENT_LIMIT) -> list[dict]:
    supported_files = [file for file in file_tree if _is_supported_analysis_file(file)]
    candidate_files = supported_files or list(file_tree)
    return candidate_files[:limit]


def _is_cancel_requested(audit_log_id: str | None) -> bool:
    if not audit_log_id:
        return False
    from ai_orchestrator.models import AIAuditLog

    row = AIAuditLog.objects.filter(id=audit_log_id).values("status", "source_metadata").first()
    # A cleared, completed, or deleted workflow must not be revived by a
    # late-ack broker redelivery or a document retry.
    return row is None or row["status"] not in {"PENDING", "PROCESSING"} or bool(
        (row["source_metadata"] or {}).get("cancel_requested")
    )


def _mark_vdr_cancelled(audit_log_id: str, deal_id: str, message: str) -> None:
    from ai_orchestrator.models import AIAuditLog

    audit_log = AIAuditLog.objects.filter(id=audit_log_id).first()
    if audit_log:
        audit_log.status = "FAILED"
        audit_log.is_success = False
        audit_log.error_message = message
        source_metadata = audit_log.source_metadata or {}
        audit_log.source_metadata = {
            **source_metadata,
            "queue_state": "cancelled",
            "cancel_requested": True,
            "cancel_reason": source_metadata.get("cancel_reason", "manual"),
        }
        audit_log.completed_at = timezone.now()
        audit_log.save(update_fields=[
            "status", "is_success", "error_message", "source_metadata", "completed_at",
        ])
        broadcast_audit_log_update(audit_log, event_type="terminal", done=True)

    deal = Deal.objects.filter(id=deal_id).first()
    if deal:
        deal.processing_status = "failed"
        deal.processing_error = message
        deal.save(update_fields=["processing_status", "processing_error"])


def _prepare_vdr_task_ids(signatures, callback_signature) -> tuple[list, object, list[str], str | None]:
    frozen_signatures = []
    child_task_ids: list[str] = []

    for signature in signatures:
        frozen = signature.freeze()
        child_task_ids.append(str(frozen.id))
        frozen_signatures.append(signature)

    callback_task_id = None
    if callback_signature is not None:
        frozen_callback = callback_signature.freeze()
        callback_task_id = str(frozen_callback.id)

    return frozen_signatures, callback_signature, child_task_ids, callback_task_id


def _update_vdr_document_queue(
    audit_log_id: str | None,
    file_info: dict,
    *,
    status: str,
    celery_task_id: str | None = None,
    document_id: str | None = None,
    error: str | None = None,
) -> None:
    if not audit_log_id:
        return
    from ai_orchestrator.models import AIAuditLog

    with transaction.atomic():
        audit = AIAuditLog.objects.select_for_update().filter(id=audit_log_id).first()
        if not audit:
            return
        metadata = dict(audit.source_metadata or {})
        running_task_id = str(getattr(getattr(current_task, "request", None), "id", "") or "")
        if (
            metadata.get("queue_version") == 2
            and metadata.get("current_task_id")
            and running_task_id != str(metadata.get("current_task_id"))
        ):
            return
        queue = [dict(item) for item in metadata.get("document_queue") or []]
        source_file_id = str(file_info.get("id") or "")
        entry = next(
            (item for item in queue if str(item.get("source_file_id") or "") == source_file_id),
            None,
        )
        if entry is None:
            entry = {
                "source_file_id": source_file_id,
                "name": file_info.get("name") or "Untitled document",
            }
            queue.append(entry)
        entry["status"] = status
        entry["updated_at"] = timezone.now().isoformat()
        if celery_task_id:
            entry["celery_task_id"] = str(celery_task_id)
        if document_id:
            entry["document_id"] = str(document_id)
        if error:
            entry["error"] = str(error)[:500]
        elif status in {"queued", "processing", "completed", "cached"}:
            entry.pop("error", None)
        metadata["document_queue"] = queue
        audit.source_metadata = metadata
        audit.save(update_fields=["source_metadata"])


def _extract_selected_files(drive_id: str | None, user_email: str, selected_file_ids: list, email_id: str | None = None) -> dict:
    """
    Downloads and extracts text for the selected files, supporting both OneDrive and Email sources.
    """
    graph = GraphAPIService()
    doc_processor = DocumentProcessorService()

    passed_files = []
    failed_files = []
    combined_text_parts = []
    
    email_obj = None
    if email_id:
        from microsoft.models import Email
        email_obj = Email.objects.filter(id=email_id).first()

    for file_id in selected_file_ids:
        file_record = {
            "file_id": file_id,
            "file_name": "unknown_file",
            "status": "failed",
            "extraction_mode": None,
            "transcription_status": TranscriptionStatus.FAILED,
            "chunking_status": ChunkingStatus.NOT_CHUNKED,
            "reason": None,
        }
        try:
            content = None
            name = "unknown_file"
            
            if file_id == "body" and email_obj:
                name = "Email Body"
                content = (email_obj.body_html or email_obj.body_text or email_obj.body_preview or "").encode('utf-8')
            elif drive_id:
                item_info = graph.get_drive_item(drive_id, file_id, user_email=user_email)
                name = item_info.get('name', 'unknown_file')
                logger.info("Selection preflight: downloading OneDrive file %s (%s)", name, file_id)
                content = graph.get_drive_item_content(user_email, file_id, drive_id=drive_id)
            elif email_obj:
                # Find attachment in email
                attachments = email_obj.attachments if isinstance(email_obj.attachments, list) else []
                att = next((a for a in attachments if a.get('id') == file_id), None)
                if att:
                    name = att.get('name', 'unknown_attachment')
                    logger.info("Selection preflight: downloading Email attachment %s (%s)", name, file_id)
                    att_content = graph.get_attachment_content(user_email, email_obj.graph_id, file_id)
                    if 'contentBytes' in att_content:
                        import base64
                        content = base64.b64decode(att_content['contentBytes'])

            file_record["file_name"] = name
            if content is None:
                file_record["reason"] = f"Could not retrieve content for {name}"
                failed_files.append(file_record)
                continue

            logger.info("Selection preflight: extracting %s (%s)", name, file_id)
            extraction = doc_processor.get_extraction_result(content, name, page_limit=None)
            extracted_text = (extraction.get("raw_extracted_text") or extraction.get("text") or "").strip()
            normalized_text = (extraction.get("normalized_text") or extraction.get("text") or extracted_text).strip()
            extraction_mode = extraction.get("mode")

            if not normalized_text:
                file_record["reason"] = extraction.get("error") or f"No readable content extracted for {name}"
                file_record["extraction_mode"] = extraction_mode
                failed_files.append(file_record)
                continue

            file_record["status"] = "passed"
            file_record["extraction_mode"] = extraction_mode
            file_record["transcription_status"] = TranscriptionStatus.COMPLETE
            file_record["text_length"] = len(normalized_text)
            file_record["extracted_text"] = extracted_text
            file_record["normalized_text"] = normalized_text
            file_record["quality_flags"] = extraction.get("quality_flags") or []
            file_record["render_metadata"] = extraction.get("render_metadata") or {}
            file_record["extraction_manifest"] = extraction.get("structured_data") or {}
            passed_files.append(file_record)
            combined_text_parts.append(f"\n--- FILE: {name} ---\n{normalized_text}")
        except Exception as e:
            file_record["reason"] = str(e)
            logger.error("Error reading selected file %s: %s", file_id, e)
            failed_files.append(file_record)

    return {
        "passed_files": passed_files,
        "failed_files": failed_files,
        "combined_text": "".join(combined_text_parts).strip(),
    }


def _build_combined_text(passed_files: list, selected_file_ids: list | None = None) -> str:
    """
    Reconstructs the final model context from preflight-cached extraction output.
    """
    selected_ids = set(selected_file_ids or [])
    parts = []
    for file in passed_files:
        if selected_ids and file.get("file_id") not in selected_ids:
            continue
        combined_text = (file.get("normalized_text") or file.get("extracted_text") or "").strip()
        if not combined_text:
            continue
        parts.append(f"\n--- FILE: {file.get('file_name', 'unknown_file')} ---\n{combined_text}")
    return "".join(parts).strip()


def _build_deal_context_from_files(files: list[dict]) -> str:
    parts = []
    for file in files:
        normalized_text = (file.get("normalized_text") or file.get("extracted_text") or "").strip()
        if not normalized_text:
            continue
        file_name = file.get("file_name") or "unknown_file"
        parts.append(f"\n\n--- DOCUMENT: {file_name} ---\n{normalized_text}")
    return "".join(parts).strip()


def _build_document_evidence_for_files(
    files: list[dict],
    *,
    ai_service,
    audit_log_id: str | None = None,
) -> tuple[list[dict], list[dict]]:
    artifacts: list[dict] = [None] * len(files)
    enriched_files: list[dict] = [None] * len(files)

    logger.info(f"[EVIDENCE-FLOW] Processing {len(files)} documents in parallel...")
    
    with ThreadPoolExecutor(max_workers=8) as executor:
        future_to_idx = {
            executor.submit(
                DocumentArtifactService.build_document_artifact,
                file_name=file.get("file_name") or "unknown_file",
                extracted_text=file.get("extracted_text") or "",
                document_type=file.get("document_type") or DocumentType.OTHER,
                extraction_mode=file.get("extraction_mode"),
                ai_service=ai_service,
                source_metadata={
                    "audit_log_id": audit_log_id,
                    "source_id": file.get("file_id"),
                    "file_name": file.get("file_name"),
                },
            ): i for i, file in enumerate(files)
        }
        
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                artifact = future.result()
                artifacts[idx] = artifact
                
                file = files[idx]
                enriched_file = dict(file)
                enriched_file["document_artifact"] = artifact
                enriched_file["normalized_text"] = artifact.get("normalized_text") or file.get("extracted_text") or ""
                enriched_file["document_reasoning"] = artifact.get("reasoning") or ""
                enriched_files[idx] = enriched_file
            except Exception as e:
                logger.error(f"Parallel document evidence extraction failed for index {idx}: {e}")
                # Fallback handled inside build_document_artifact if needed, but we ensure we don't crash the list reassembly
                if artifacts[idx] is None:
                    # Minimum fallback
                    artifacts[idx] = {"document_name": files[idx].get("file_name", "error_file"), "metrics": [], "claims": []}
                if enriched_files[idx] is None:
                    enriched_files[idx] = dict(files[idx])

    # Filter out any possible None entries just in case
    return [a for a in artifacts if a is not None], [f for f in enriched_files if f is not None]


def _build_synthesis_metadata(
    *,
    document_evidence: list[dict],
    supporting_raw_chunks: list[dict],
    extra: dict | None = None,
) -> dict:
    payload = dict(extra or {})
    payload["document_evidence_json"] = json.dumps(document_evidence, default=str)
    payload["supporting_raw_chunks_json"] = json.dumps(supporting_raw_chunks, default=str)
    return payload


def _normalize_synthesis_result(
    analysis: dict | None,
    *,
    analysis_kind: str,
    document_evidence: list[dict],
    analysis_input_files: list[dict],
    failed_files: list[dict],
    previous_snapshot: dict | None = None,
    documents_analyzed: list[str] | None = None,
) -> dict:
    base_analysis = analysis if isinstance(analysis, dict) else {}
    normalized = DealCreationService.normalize_analysis_payload(
        base_analysis,
        previous_snapshot=previous_snapshot,
        analysis_kind=analysis_kind,
        documents_analyzed=documents_analyzed or [
            file.get("file_name") for file in analysis_input_files if file.get("file_name")
        ],
        analysis_input_files=analysis_input_files,
        failed_files=failed_files,
    )
    if not isinstance(normalized.get("document_evidence"), list) or not normalized.get("document_evidence"):
        normalized["document_evidence"] = document_evidence
    metadata = normalized.setdefault("metadata", {})
    metadata["analysis_input_files"] = analysis_input_files
    metadata["failed_files"] = failed_files
    metadata["documents_analyzed"] = documents_analyzed or metadata.get("documents_analyzed") or [
        file.get("file_name") for file in analysis_input_files if file.get("file_name")
    ]
    return normalized


def _resolve_initial_analysis_status(deal: Deal, file_id: str | None, file_name: str | None) -> tuple[str, str | None]:
    analysis = deal.analyses.filter(version=1).first()
    metadata = (analysis.analysis_json or {}).get("metadata", {}) if analysis else {}
    normalized_name = (file_name or "").strip().lower()

    for file in metadata.get("analysis_input_files", []) or metadata.get("passed_files", []):
        if file_id and str(file.get("file_id") or "") == str(file_id):
            return InitialAnalysisStatus.SELECTED_AND_ANALYZED, None
        if normalized_name and str(file.get("file_name") or "").strip().lower() == normalized_name:
            return InitialAnalysisStatus.SELECTED_AND_ANALYZED, None

    for file in metadata.get("failed_files", []):
        if file_id and str(file.get("file_id") or "") == str(file_id):
            return InitialAnalysisStatus.SELECTED_FAILED, file.get("reason")
        if normalized_name and str(file.get("file_name") or "").strip().lower() == normalized_name:
            return InitialAnalysisStatus.SELECTED_FAILED, file.get("reason")

    return InitialAnalysisStatus.NOT_SELECTED, None


def _is_full_transcription(doc: DealDocument) -> bool:
    return (
        doc.transcription_status == TranscriptionStatus.COMPLETE
        and bool((doc.extracted_text or "").strip())
    )


def _prepare_document_update_from_extraction(extraction: dict, *, full: bool) -> dict:
    mode = extraction.get("mode")
    if mode not in {ExtractionMode.DOCPROC_REMOTE, ExtractionMode.MULTIMODAL_MODEL, ExtractionMode.FALLBACK_TEXT}:
        mode = None
    raw_extracted_text = (extraction.get("raw_extracted_text") or extraction.get("text") or "").strip()
    normalized_text = (extraction.get("normalized_text") or extraction.get("text") or raw_extracted_text).strip()
    return {
        "extracted_text": raw_extracted_text,
        "normalized_text": normalized_text,
        "extraction_mode": mode,
        "transcription_status": (
            TranscriptionStatus.COMPLETE if full and normalized_text else TranscriptionStatus.PARTIAL if normalized_text else TranscriptionStatus.FAILED
        ),
        "last_transcribed_at": timezone.now() if normalized_text else None,
        "extraction_manifest": extraction.get("structured_data") or {},
    }


def _vectorize_document_and_capture(
    doc: DealDocument,
    embed_service: EmbeddingService,
    *,
    parent_audit_id: str | None = None,
    celery_task_id: str | None = None,
) -> int:
    """Vectorize one document and expose the operation as its own audit run."""
    started_at = time.monotonic()
    audit_log = None
    base_metadata = {
        "workflow_stage": "document_embedding",
        "parent_audit_id": str(parent_audit_id or ""),
        "deal_id": str(doc.deal_id),
        "deal_title": doc.deal.title,
        "document_id": str(doc.id),
        "document_title": doc.title,
        "document_type": doc.document_type,
        "artifact_pipeline_version": DocumentArtifactService.ARTIFACT_PIPELINE_VERSION,
        "chunk_size_chars": getattr(embed_service, "chunk_size", None),
        "chunk_overlap_chars": getattr(embed_service, "chunk_overlap", None),
    }
    try:
        audit_log = AIRuntimeService.create_audit_log(
            source_type="document_embedding",
            source_id=str(doc.id),
            context_label=f"Document Embedding: {doc.title}",
            status="PROCESSING",
            is_success=False,
            model_used=embed_service.model_name,
            system_prompt="Create retrieval chunks and vector embeddings for one completed VDR document artifact.",
            user_prompt=f"Embed document {doc.title} for deal {doc.deal.title}.",
            source_metadata=base_metadata,
            celery_task_id=celery_task_id,
        )
        broadcast_audit_log_update(audit_log, event_type="snapshot", done=False)
    except Exception as exc:
        # Audit visibility must not make document indexing unavailable.
        logger.warning("Could not create document embedding audit log for %s: %s", doc.id, exc)

    try:
        success = embed_service.vectorize_document(doc)
        chunk_count = 0
        if success:
            chunk_count = DocumentChunk.objects.filter(
                deal=doc.deal,
                source_type='document',
                source_id=str(doc.id),
            ).count()
        if not chunk_count:
            detail = getattr(embed_service, "_last_embedding_error", "") or "No retrieval chunks were created."
            raise ValueError(detail)
    except Exception as exc:
        if audit_log:
            audit_log.status = "FAILED"
            audit_log.is_success = False
            audit_log.error_message = str(exc)
            audit_log.request_duration_ms = int((time.monotonic() - started_at) * 1000)
            audit_log.completed_at = timezone.now()
            audit_log.source_metadata = {
                **base_metadata,
                "embedding_status": "failed",
                "embedding_error": str(exc),
            }
            audit_log.save(update_fields=[
                "status", "is_success", "error_message", "request_duration_ms",
                "completed_at", "source_metadata",
            ])
            try:
                broadcast_audit_log_update(audit_log, event_type="terminal", done=True)
            except Exception as broadcast_exc:
                logger.warning("Could not broadcast failed embedding audit %s: %s", audit_log.id, broadcast_exc)
        raise

    if audit_log:
        audit_log.status = "COMPLETED"
        audit_log.is_success = True
        audit_log.error_message = None
        audit_log.raw_response = json.dumps({"chunk_count": chunk_count})
        audit_log.request_duration_ms = int((time.monotonic() - started_at) * 1000)
        audit_log.completed_at = timezone.now()
        audit_log.source_metadata = {
            **base_metadata,
            "embedding_status": "completed",
            "chunk_count": chunk_count,
        }
        audit_log.save(update_fields=[
            "status", "is_success", "error_message", "raw_response",
            "request_duration_ms", "completed_at", "source_metadata",
        ])
        try:
            broadcast_audit_log_update(audit_log, event_type="terminal", done=True)
        except Exception as exc:
            logger.warning("Could not broadcast completed embedding audit %s: %s", audit_log.id, exc)
    return chunk_count


def _has_reusable_document_artifact(
    document: DealDocument | None,
    *,
    source_etag: str,
    force_fresh: bool,
) -> bool:
    """Return whether inference is complete and only indexing may remain."""
    if not document or force_fresh:
        return False
    source = document.evidence_json.get("source_metadata", {}) if isinstance(document.evidence_json, dict) else {}
    source_unchanged = not source_etag or source_etag == str(source.get("source_etag") or "")
    return bool(
        source_unchanged
        and source.get("artifact_pipeline_version") == DocumentArtifactService.ARTIFACT_PIPELINE_VERSION
        and (document.normalized_text or document.extracted_text or "").strip()
        and DocumentArtifactService.artifact_status(document.evidence_json)
        == DocumentArtifactService.STATUS_COMPLETE
    )


def _has_reusable_document_extraction(
    document: DealDocument | None,
    *,
    source_etag: str,
    artifact_run_id: str,
    force_fresh: bool,
) -> bool:
    """Return whether a failed document attempt can resume its exact source text."""
    # A fresh run excludes older runs, but must resume its own checkpoint.
    if not document or not artifact_run_id:
        return False
    source = document.evidence_json.get("source_metadata", {}) if isinstance(document.evidence_json, dict) else {}
    source_unchanged = not source_etag or source_etag == str(source.get("source_etag") or "")
    text = (document.normalized_text or document.extracted_text or "").strip()
    return bool(
        source_unchanged
        and str(source.get("artifact_run_id") or "") == artifact_run_id
        and source.get("artifact_pipeline_version") == DocumentArtifactService.ARTIFACT_PIPELINE_VERSION
        and source.get("artifact_source_sha256") == hashlib.sha256(text.encode("utf-8")).hexdigest()
        and source.get("artifact_segment_count")
        and text
    )


def _sync_deal_extracted_text_for_documents(deal: Deal, docs: list[DealDocument]) -> None:
    existing = deal.extracted_text or ""
    additions = []
    for doc in docs:
        text = (doc.normalized_text or doc.extracted_text or "").strip()
        if not text:
            continue
        marker = f"--- DOCUMENT: {doc.title} ---"
        if marker in existing:
            continue
        additions.append(f"\n\n{marker}\n{text}")
    if additions:
        deal.extracted_text = existing + "".join(additions)
        deal.save(update_fields=['extracted_text'])


def _build_folder_doc_result(file_info: dict, extraction: dict) -> dict:
    extracted_text = (extraction.get("raw_extracted_text") or extraction.get("text") or "").strip()
    normalized_text = (extraction.get("normalized_text") or extraction.get("text") or extracted_text).strip()
    return {
        "file_id": file_info.get("id"),
        "file_name": file_info.get("name") or "unknown_file",
        "path": file_info.get("path"),
        "drive_id": file_info.get("driveId"),
        "status": "passed" if normalized_text else "failed",
        "reason": None if normalized_text else (extraction.get("error") or "No readable content extracted"),
        "extraction_mode": extraction.get("mode"),
        "transcription_status": extraction.get("transcription_status"),
        "chunking_status": ChunkingStatus.NOT_CHUNKED,
        "text_length": len(normalized_text),
        "extracted_text": extracted_text,
        "normalized_text": normalized_text,
        "quality_flags": extraction.get("quality_flags") or [],
        "render_metadata": extraction.get("render_metadata") or {},
        "extraction_manifest": extraction.get("structured_data") or {},
    }


def _analysis_document_to_result(doc: FolderAnalysisDocument) -> dict:
    artifact = DocumentArtifactService.artifact_from_analysis_document(doc)
    return {
        "analysis_document_id": str(doc.id),
        "file_id": doc.source_file_id,
        "file_name": doc.file_name,
        "path": doc.file_path,
        "drive_id": doc.source_drive_id,
        "status": "passed" if (doc.normalized_text or "").strip() else "failed",
        "reason": doc.error_message,
        "document_type": doc.document_type,
        "extraction_mode": doc.extraction_mode,
        "transcription_status": doc.transcription_status,
        "chunking_status": doc.chunking_status,
        "text_length": len((doc.normalized_text or "").strip()),
        "extracted_text": (doc.raw_extracted_text or "").strip(),
        "normalized_text": (doc.normalized_text or "").strip(),
        "quality_flags": doc.quality_flags or [],
        "render_metadata": doc.render_metadata or {},
        "extraction_manifest": doc.extraction_manifest or {},
        "document_artifact": artifact,
        "document_reasoning": doc.reasoning or artifact.get("reasoning") or "",
        "chunk_count": doc.chunk_count or 0,
    }


def _persist_folder_analysis_document(
    *,
    audit_log_id: str,
    file_info: dict,
    extraction: dict,
    ai_service,
    embed_service: EmbeddingService,
) -> FolderAnalysisDocument:
    raw_extracted_text = (extraction.get("raw_extracted_text") or extraction.get("text") or "").strip()
    normalized_text = (extraction.get("normalized_text") or extraction.get("text") or raw_extracted_text).strip()
    extraction_manifest = extraction.get("structured_data") or {}
    normalized_text = DocumentArtifactService.normalize_source_text(
        file_name=file_info.get("name") or "unknown_file",
        extracted_text=normalized_text,
        extraction_manifest=extraction_manifest,
    )
    extraction_mode = extraction.get("mode")
    if extraction_mode not in {ExtractionMode.DOCPROC_REMOTE, ExtractionMode.MULTIMODAL_MODEL, ExtractionMode.FALLBACK_TEXT}:
        extraction_mode = extraction_mode or None

    defaults = {
        "source_drive_id": file_info.get("driveId") or "",
        "file_name": file_info.get("name") or "unknown_file",
        "file_path": file_info.get("path") or "",
        "document_type": file_info.get("document_type") or DocumentType.OTHER,
        "raw_extracted_text": raw_extracted_text,
        "normalized_text": normalized_text,
        "extraction_mode": extraction_mode,
        "transcription_status": extraction.get("transcription_status") or (
            TranscriptionStatus.COMPLETE if normalized_text else TranscriptionStatus.FAILED
        ),
        "chunking_status": ChunkingStatus.NOT_CHUNKED,
        "quality_flags": extraction.get("quality_flags") or [],
        "render_metadata": extraction.get("render_metadata") or {},
        "extraction_manifest": extraction_manifest,
        "error_message": extraction.get("error") if not normalized_text else None,
        "last_transcribed_at": timezone.now() if normalized_text else None,
    }

    analysis_doc, _ = FolderAnalysisDocument.objects.update_or_create(
        audit_log_id=audit_log_id,
        source_file_id=file_info.get("id"),
        defaults=defaults,
    )

    if normalized_text:
        # Check if we already have normalized JSON (from the email pipeline)
        pre_normalized = extraction.get("normalized_json")
        
        if pre_normalized and isinstance(pre_normalized, dict) and "metrics" in pre_normalized:
            # OPTIMIZED: Use the high-fidelity data we already have
            artifact = pre_normalized
        else:
            # LEGACY: Trigger a new analysis pass (standard folder behavior)
            artifact = DocumentArtifactService.build_document_artifact(
                file_name=analysis_doc.file_name,
                extracted_text=normalized_text,
                document_type=analysis_doc.document_type,
                extraction_mode=analysis_doc.extraction_mode,
                ai_service=ai_service,
                extraction_manifest=extraction_manifest,
                source_metadata={
                    "audit_log_id": audit_log_id,
                    "source_id": analysis_doc.source_file_id,
                    "file_name": analysis_doc.file_name,
                },
            )
        
        DocumentArtifactService.persist_analysis_artifact(analysis_doc, artifact)
        embed_service.vectorize_analysis_document(analysis_doc)
        analysis_doc.refresh_from_db()
    else:
        analysis_doc.is_indexed = False
        analysis_doc.chunk_count = 0
        analysis_doc.chunking_status = ChunkingStatus.NOT_CHUNKED
        analysis_doc.save(update_fields=["is_indexed", "chunk_count", "chunking_status"])

    return analysis_doc

@shared_task(bind=True)
def analyze_folder_async(self, drive_id: str, folder_id: str, user_email: str, audit_log_id: str = None):
    """
    Performs direct folder analysis: traversal, extraction of up to the
    configured document limit, and final synthesis.
    """
    logger.info(f"Starting async folder traversal for {folder_id}")
    
    from microsoft.services.graph_service import GraphAPIService
    from ai_orchestrator.models import AIAuditLog, AIPersonality, AISkill
    from ai_orchestrator.services.ai_processor import AIProcessorService
    
    # 1. Recover or Create Audit Log
    if audit_log_id:
        try:
            audit_log = AIAuditLog.objects.get(id=audit_log_id)
            log_worker_event(audit_log, f"Worker picking up traversal for folder {folder_id}", status='PROCESSING')
        except AIAuditLog.DoesNotExist:
            audit_log_id = None
            
    if not audit_log_id:
        personality = AIPersonality.objects.filter(is_default=True).first()
        skill = AISkill.objects.filter(name='deal_extraction').first()
        
        default_model = AIRuntimeService.get_text_model(personality)
        
        audit_log = AIRuntimeService.create_audit_log(
            source_type='onedrive_folder',
            source_id=folder_id,
            personality=personality,
            skill=skill,
            status='PROCESSING',
            is_success=False,
            model_used=default_model,
            system_prompt="Forensic traversal...",
            user_prompt=f"Traversing folder: {folder_id}",
            celery_task_id=self.request.id,
        )
        log_worker_event(audit_log, f"Initialized traversal log for folder {folder_id}")

    graph = GraphAPIService()
    
    try:
        # 1. Traverse recursively
        log_worker_event(audit_log, "Querying Microsoft Graph for folder tree...")
        file_tree = graph.get_folder_tree(drive_id, folder_id, user_email=user_email)
        if not file_tree:
            log_worker_event(audit_log, "No files found in specified folder.", status='FAILED', done=True)
            return {"error": "No files found"}

        # 2. Manual Selection Path (Restored)
        selected_files = _select_folder_analysis_files(file_tree)
        selected_file_ids = [file.get("id") for file in selected_files if file.get("id")]
        log_worker_event(
            audit_log,
            f"Traversal complete. Discovered {len(file_tree)} files. Interaction required for document selection.",
            status='COMPLETED',
            done=True
        )
        audit_log.is_success = True
        audit_log.source_metadata = {
            "file_tree": file_tree,
            "drive_id": drive_id,
            "folder_id": folder_id,
            "total_files": len(file_tree),
            "selected_files_count": len(selected_files),
            "selected_file_ids": selected_file_ids,
            "workflow_stage": "traversal_complete",
            "interaction_status": "pending",
            "interaction_mode": "editable",
        }
        audit_log.save(update_fields=["source_metadata", "is_success", "status"])

        return {
            "status": "success",
            "phase": "traversal",
            "audit_log_id": str(audit_log.id),
            "folder_id": folder_id,
            "total_files": len(file_tree),
            "file_tree": file_tree,
            "drive_id": drive_id,
            "user_email": user_email,
        }
    except Exception as e:
        log_worker_event(audit_log, f"Traversal error: {str(e)}", status='FAILED', done=True)
        raise e


@shared_task(bind=True)
def process_single_folder_analysis_document_async(self, file_info: dict, drive_id: str, user_email: str, audit_log_id: str):
    """
    Atomized task for initial folder analysis.
    Downloads, transcribes, and returns a normalized file record.
    """
    from ai_orchestrator.models import AIAuditLog

    file_name = file_info.get("name") or "unknown_file"
    graph = GraphAPIService()
    doc_processor = DocumentProcessorService()
    embed_service = EmbeddingService()
    from ai_orchestrator.services.ai_processor import AIProcessorService

    audit_log = AIAuditLog.objects.filter(id=audit_log_id).first()
    if _is_cancel_requested(audit_log_id):
        return {"status": "cancelled", "file_name": file_name, "file_id": file_info.get("id"), "reason": "manual termination requested"}

    try:
        if audit_log:
            log_worker_event(audit_log, f"Processing document {file_name}", status='PROCESSING')

        content = graph.get_drive_item_content(user_email, file_info.get("id"), drive_id=drive_id)
        extraction = doc_processor.get_evidence_extraction_result(content, file_name)
        ai_service = AIProcessorService()
        analysis_doc = _persist_folder_analysis_document(
            audit_log_id=audit_log_id,
            file_info=file_info,
            extraction=extraction,
            ai_service=ai_service,
            embed_service=embed_service,
        )
        return _analysis_document_to_result(analysis_doc)
    except Exception as e:
        logger.error("Direct folder document processing failed for %s: %s", file_name, e)
        analysis_doc, _ = FolderAnalysisDocument.objects.update_or_create(
            audit_log_id=audit_log_id,
            source_file_id=file_info.get("id"),
            defaults={
                "source_drive_id": file_info.get("driveId") or "",
                "file_name": file_name,
                "file_path": file_info.get("path") or "",
                "document_type": file_info.get("document_type") or DocumentType.OTHER,
                "transcription_status": TranscriptionStatus.FAILED,
                "chunking_status": ChunkingStatus.NOT_CHUNKED,
                "error_message": str(e),
                "quality_flags": ["document_processing_failed"],
            },
        )
        return _analysis_document_to_result(analysis_doc)


@shared_task(bind=True)
def finalize_folder_analysis_async(self, results, drive_id: str, folder_id: str, user_email: str, audit_log_id: str):
    """
    Chord callback for initial direct folder analysis.
    Builds document evidence and final synthesis from atomized document results.
    """
    from ai_orchestrator.models import AIAuditLog
    from ai_orchestrator.services.ai_processor import AIProcessorService

    audit_log = AIAuditLog.objects.get(id=audit_log_id)
    analysis_docs = list(FolderAnalysisDocument.objects.filter(audit_log_id=audit_log_id).order_by("created_at"))
    persisted_results = [_analysis_document_to_result(doc) for doc in analysis_docs]
    passed_files = [result for result in persisted_results if result.get("status") == "passed"]
    failed_files = [result for result in persisted_results if result.get("status") != "passed"]

    if _is_cancel_requested(audit_log_id):
        audit_log.status = 'FAILED'
        audit_log.is_success = False
        audit_log.error_message = "Task manually terminated by forensic user."
        audit_log.source_metadata = {
            **(audit_log.source_metadata or {}),
            "passed_files": passed_files,
            "failed_files": failed_files,
            "workflow_stage": "analysis_complete",
        }
        audit_log.save(update_fields=["status", "is_success", "error_message", "source_metadata"])
        broadcast_audit_log_update(audit_log, event_type="terminal", done=True)
        return {"error": "cancelled"}

    if not passed_files:
        audit_log.status = 'FAILED'
        audit_log.is_success = False
        audit_log.error_message = "No readable content extracted from selected files."
        audit_log.source_metadata = {
            **(audit_log.source_metadata or {}),
            "passed_files": [],
            "failed_files": failed_files,
            "workflow_stage": "analysis_complete",
        }
        audit_log.save(update_fields=["status", "is_success", "error_message", "source_metadata"])
        broadcast_audit_log_update(audit_log, event_type="terminal", done=True)
        return {"error": "No readable content extracted from selected files"}

    log_worker_event(audit_log, f"Building document evidence for {len(passed_files)} readable files...", status='PROCESSING')
    ai_service = AIProcessorService()
    document_evidence, enriched_files = _build_document_evidence_for_files(
        passed_files,
        ai_service=ai_service,
        audit_log_id=str(audit_log.id),
    )
    supporting_raw_chunks = DocumentArtifactService.build_supporting_raw_chunks(document_evidence)
    meta = _build_synthesis_metadata(
        document_evidence=document_evidence,
        supporting_raw_chunks=supporting_raw_chunks,
        extra={
            '_source_metadata': audit_log.source_metadata,
            'audit_log_id': str(audit_log.id),
            'celery_task_id': self.request.id,
            'context_label': audit_log.context_label,
            'chat_template_kwargs': {'enable_thinking': False},
        },
    )

    result = ai_service.process_content(
        content="Synthesize the final deal analysis from the supplied document evidence and supporting raw chunks.",
        skill_name="deal_synthesis",
        source_type='onedrive_folder',
        metadata=meta,
    )
    if isinstance(result, dict) and 'parsed_json' in result:
        analysis = result['parsed_json']
        raw_thinking = result.get('thinking', '')
    else:
        analysis = result if isinstance(result, dict) else {}
        raw_thinking = analysis.get('thinking', '') if isinstance(analysis, dict) else ""

    normalized_analysis = _normalize_synthesis_result(
        analysis,
        analysis_kind=AnalysisKind.INITIAL,
        document_evidence=document_evidence,
        analysis_input_files=enriched_files,
        failed_files=failed_files,
    )
    metadata = normalized_analysis.setdefault("metadata", {})
    metadata["selected_files_count"] = len(persisted_results) or len(results)
    metadata["passed_files_count"] = len(enriched_files)
    metadata["failed_files_count"] = len(failed_files)

    audit_log.source_metadata = {
        **(audit_log.source_metadata or {}),
        "passed_files": enriched_files,
        "failed_files": failed_files,
        "analysis_input_files": enriched_files,
        "workflow_stage": "analysis_complete",
    }
    audit_log.save(update_fields=["source_metadata"])
    log_worker_event(audit_log, f"Direct folder analysis complete for {len(enriched_files)} files.", status='COMPLETED', done=True)

    return {
        "status": "success",
        "phase": "analysis",
        "audit_log_id": str(audit_log.id),
        "folder_id": folder_id,
        "total_files": len(persisted_results) or len(results),
        "preview_files_analyzed": len(enriched_files),
        "preview_text": _build_deal_context_from_files(enriched_files),
        "preliminary_data": normalized_analysis,
        "raw_thinking": raw_thinking,
        "analyzed_files": [file["file_name"] for file in enriched_files],
        "passed_files": enriched_files,
        "failed_files": failed_files,
        "file_tree": (audit_log.source_metadata or {}).get("file_tree", []),
        "selected_file_ids": (audit_log.source_metadata or {}).get("selected_file_ids", []),
        "drive_id": drive_id,
        "user_email": user_email,
    }

@shared_task(bind=True)
def analyze_selection_async(self, session_id: str, audit_log_id: str, selected_file_ids: list):
    """
    Performs AI extraction and deal modeling based on a manual selection of files.
    """
    logger.info("Starting selection analysis for session %s with %s files", session_id, len(selected_file_ids))
    
    from ai_orchestrator.services.ai_processor import AIProcessorService
    from ai_orchestrator.models import AIAuditLog
    
    try:
        audit_log = AIAuditLog.objects.get(id=audit_log_id)
        log_worker_event(audit_log, f"Worker starting AI analysis for {len(selected_file_ids)} documents", status='PROCESSING')
    except AIAuditLog.DoesNotExist:
        logger.error("Audit log %s not found for selection analysis", audit_log_id)
        return {"error": "Audit log not found"}

    try:
        cache_key = f"folder_sync_{session_id}"
        session_data = cache.get(cache_key)
        
        if not session_data:
            log_worker_event(audit_log, f"Session {session_id} expired. Re-open log to retry.", status='FAILED', done=True)
            return {"error": "Session expired"}

        passed_files = session_data.get("passed_files", [])
        failed_files = session_data.get("failed_files", [])
        selected_set = set(selected_file_ids)
        approved_files = [file for file in passed_files if file.get("file_id") in selected_set]

        log_worker_event(audit_log, f"Compiled context for {len(approved_files)} documents. Sending to AI VM...")
        source_type = audit_log.source_type
        audit_log.source_metadata = {
            **(audit_log.source_metadata or {}),
            "selected_files_count": len(selected_file_ids),
            "passed_files_count": len(approved_files),
            "failed_files_count": len(failed_files),
            "selected_file_ids": selected_file_ids,
            "passed_files": passed_files,
            "failed_files": failed_files,
            "analysis_input_files": approved_files,
            "workflow_stage": "analysis_complete",
            "source_type": source_type,
        }
        audit_log.save(update_fields=['source_metadata'])

        analysis = {}
        raw_thinking = ""
        normalized_analysis = {}
        if approved_files:
            ai_service = AIProcessorService()
            document_evidence, enriched_files = _build_document_evidence_for_files(
                approved_files,
                ai_service=ai_service,
                audit_log_id=str(audit_log.id),
            )
            supporting_raw_chunks = DocumentArtifactService.build_supporting_raw_chunks(document_evidence)
            meta = {
                '_source_metadata': audit_log.source_metadata,
                'audit_log_id': str(audit_log.id),
                'celery_task_id': self.request.id,
                'context_label': audit_log.context_label,
                'chat_template_kwargs': {'enable_thinking': False},
            }
            meta = _build_synthesis_metadata(
                document_evidence=document_evidence,
                supporting_raw_chunks=supporting_raw_chunks,
                extra=meta,
            )
            
            result = ai_service.process_content(
                content="Synthesize the final deal analysis from the supplied document evidence and supporting raw chunks.",
                skill_name="deal_synthesis",
                source_type=source_type,
                metadata=meta
            )
            log_worker_event(audit_log, "AI Analysis complete.")
            if isinstance(result, dict) and 'parsed_json' in result:
                analysis = result['parsed_json']
                raw_thinking = result.get('thinking', '')
            else:
                analysis = result if isinstance(result, dict) else {}
                raw_thinking = analysis.get('thinking', '') if isinstance(analysis, dict) else ""
            approved_files = enriched_files
            normalized_analysis = _normalize_synthesis_result(
                analysis,
                analysis_kind=AnalysisKind.INITIAL,
                document_evidence=document_evidence,
                analysis_input_files=approved_files,
                failed_files=failed_files,
            )

        if isinstance(normalized_analysis, dict) and normalized_analysis:
            metadata = normalized_analysis.setdefault("metadata", {})
            metadata["selected_files_count"] = len(selected_file_ids)
            metadata["passed_files_count"] = len(approved_files)
            metadata["failed_files_count"] = len(failed_files)
            metadata["passed_files"] = passed_files
            metadata["failed_files"] = failed_files
            metadata["analysis_input_files"] = approved_files
            normalized_analysis["document_evidence"] = normalized_analysis.get("document_evidence") if isinstance(normalized_analysis.get("document_evidence"), list) else document_evidence if 'document_evidence' in locals() else []
            normalized_analysis["missing_information_requests"] = normalized_analysis.get("missing_information_requests") if isinstance(normalized_analysis.get("missing_information_requests"), list) else []
            normalized_analysis["cross_document_conflicts"] = normalized_analysis.get("cross_document_conflicts") if isinstance(normalized_analysis.get("cross_document_conflicts"), list) else []

        return {
            "phase": "analysis",
            "status": "success",
            "folder_id": session_data.get("folder_id"),
            "total_files": len(selected_file_ids),
            "preview_files_analyzed": len(approved_files),
            "preview_text": _build_deal_context_from_files(approved_files),
            "preliminary_data": normalized_analysis if normalized_analysis else analysis,
            "raw_thinking": raw_thinking,
            "analyzed_files": [file["file_name"] for file in approved_files],
            "passed_files": approved_files,
            "failed_files": failed_files,
            "drive_id": session_data.get("drive_id"),
            "user_email": session_data.get("user_email")
        }
    except Exception as e:
        audit_log.status = 'FAILED'
        audit_log.error_message = str(e)
        audit_log.save()
        broadcast_audit_log_update(audit_log, event_type="terminal", done=True)
        raise e


@shared_task(bind=True)
def preflight_selection_async(self, drive_id: str | None, folder_id: str | None, user_email: str, audit_log_id: str, selected_file_ids: list, session_id: str):
    """
    Parallelized autonomous extraction and synthesis after user selection.
    """
    from ai_orchestrator.models import AIAuditLog
    from celery import chord

    try:
        audit_log = AIAuditLog.objects.get(id=audit_log_id)
        log_worker_event(audit_log, f"Worker starting parallel analysis for {len(selected_file_ids)} files", status='PROCESSING')
    except AIAuditLog.DoesNotExist:
        return {"error": "Audit log not found"}

    try:
        cache_key = f"folder_sync_{session_id}"
        session_data = cache.get(cache_key) or {}
        file_tree = session_data.get("file_tree", [])
        
        # 1. Map selected IDs back to full file metadata for the parallel workers
        id_to_file = {f.get("id"): f for f in file_tree if f.get("id")}
        selected_files_meta = [id_to_file[fid] for fid in selected_file_ids if fid in id_to_file]
        
        if not selected_files_meta:
            log_worker_event(audit_log, "No valid files found in selection metadata.", status='FAILED', done=True)
            return {"error": "No valid files found"}

        log_worker_event(audit_log, f"Launching parallel extraction for {len(selected_files_meta)} files...", status='PROCESSING')

        # 2. Launch Autonomous Parallel Chord
        header = [
            process_single_folder_analysis_document_async.s(
                file_info=file, 
                drive_id=drive_id, 
                user_email=user_email, 
                audit_log_id=str(audit_log.id)
            ).set(queue='high_priority') 
            for file in selected_files_meta
        ]
        
        callback = finalize_folder_analysis_async.s(
            drive_id=drive_id,
            folder_id=folder_id,
            user_email=user_email,
            audit_log_id=str(audit_log.id)
        ).set(queue='high_priority')

        chord(header)(callback)

        # Update metadata to reflect we've moved to parallel phase
        audit_log.source_metadata = {
            **(audit_log.source_metadata or {}),
            "selected_files_count": len(selected_file_ids),
            "workflow_stage": "parallel_analysis_queued",
            "interaction_status": "completed",
            "interaction_mode": "read_only",
        }
        audit_log.save(update_fields=["source_metadata"])

        return {
            "phase": "parallel_analysis_queued",
            "status": "success",
            "audit_log_id": str(audit_log.id),
            "session_id": session_id,
            "selected_count": len(selected_files_meta)
        }

    except Exception as e:
        log_worker_event(audit_log, f"Parallel queue error: {str(e)}", status='FAILED', done=True)
        audit_log.status = 'FAILED'
        audit_log.error_message = str(e)
        audit_log.save()
        broadcast_audit_log_update(audit_log, event_type="terminal", done=True)
        raise e

@shared_task(
    bind=True,
    # Segment-boundary yields are Celery retries too, but must not consume the
    # three attempts reserved for genuine document failures.
    max_retries=None,
    # Only observed VM processing consumes the segment allowance. A document
    # wall-clock deadline would also kill legitimate slot/service waiting.
    soft_time_limit=0,
    time_limit=0,
)
def process_single_document_async(
    self,
    file_info,
    deal_id,
    user_email,
    is_preview,
    audit_log_id=None,
    resume_artifact_run_id=None,
    force_fresh=False,
    queue_generation=None,
    queue_unit_key=None,
    failure_retries=0,
):
    """
    Atomized task to process a single document from OneDrive.
    """
    logger.info(f"Atomized Task: Processing file {file_info.get('name')} for Deal {deal_id}")
    
    from ai_orchestrator.services.ai_processor import AIProcessorService

    graph_service = GraphAPIService()
    doc_processor = DocumentProcessorService()
    embed_service = EmbeddingService()
    ai_service = AIProcessorService()
    
    file_id = file_info.get('id')
    file_name = file_info.get('name')
    drive_id = file_info.get('driveId')
    
    if not file_id or not file_name:
        return {"status": "skipped", "reason": "missing file info"}

    if queue_generation is not None:
        from deals.services.vdr_queue import delivery_is_current, heartbeat, start_heartbeat
        if not delivery_is_current(
            str(audit_log_id), task_id=str(self.request.id), generation=queue_generation,
            unit_key=str(queue_unit_key or file_id),
        ):
            return {"status": "stale", "file": file_name, "reason": "Superseded VDR delivery."}
        heartbeat(
            str(audit_log_id), task_id=str(self.request.id), generation=queue_generation,
            unit_key=str(queue_unit_key or file_id), worker_id=(
                os.getenv("RAILWAY_DEPLOYMENT_ID") or str(getattr(self.request, "hostname", "") or "")
            ),
        )
        start_heartbeat(
            str(audit_log_id), task_id=str(self.request.id), generation=queue_generation,
            unit_key=str(queue_unit_key or file_id), worker_id=(
                os.getenv("RAILWAY_DEPLOYMENT_ID") or str(getattr(self.request, "hostname", "") or "")
            ),
        )

    def delivery_cancelled() -> bool:
        if _is_cancel_requested(audit_log_id):
            return True
        if queue_generation is None:
            return False
        from deals.services.vdr_queue import delivery_is_current
        return not delivery_is_current(
            str(audit_log_id), task_id=str(self.request.id), generation=queue_generation,
            unit_key=str(queue_unit_key or file_id),
        )

    def higher_priority_work_is_waiting() -> bool:
        from deals.services.vdr_queue import higher_priority_work_waiting

        return higher_priority_work_waiting(
            exclude_task_id=str(self.request.id),
            exclude_audit_log_id=str(audit_log_id or ""),
        )

    def durable_delivery_superseded() -> bool:
        if queue_generation is None:
            return False
        from deals.services.vdr_queue import delivery_ownership_matches

        return not delivery_ownership_matches(
            str(audit_log_id), task_id=str(self.request.id), generation=queue_generation,
            unit_key=str(queue_unit_key or file_id),
        )

    try:
        _update_vdr_document_queue(
            audit_log_id,
            file_info,
            status="processing",
            celery_task_id=str(self.request.id),
        )
        if delivery_cancelled():
            _update_vdr_document_queue(audit_log_id, file_info, status="cancelled")
            return {"status": "cancelled", "file": file_name, "reason": "manual termination requested"}

        deal = Deal.objects.get(id=deal_id)
        existing_doc = DealDocument.objects.filter(deal=deal, onedrive_id=file_id).first()
        source_url = str(file_info.get("webUrl") or "").strip()
        if existing_doc and source_url and existing_doc.file_url != source_url:
            existing_doc.file_url = source_url
            existing_doc.save(update_fields=["file_url"])

        if (
            force_fresh
            and existing_doc
            and existing_doc.is_indexed
            and DocumentArtifactService.artifact_complete(existing_doc)
        ):
            if existing_doc.error_message:
                existing_doc.error_message = None
                existing_doc.save(update_fields=["error_message"])
            _update_vdr_document_queue(
                audit_log_id,
                file_info,
                status="cached",
                document_id=str(existing_doc.id),
            )
            return {
                "status": "cached",
                "file": file_name,
                "document_id": str(existing_doc.id),
                "fresh_skipped": True,
                "reason": "Document is already fully indexed.",
            }

        source_etag = str(file_info.get("eTag") or file_info.get("cTag") or "")
        artifact_run_id = str(resume_artifact_run_id or audit_log_id or self.request.id)
        existing_source = (
            existing_doc.evidence_json.get("source_metadata", {})
            if existing_doc and isinstance(existing_doc.evidence_json, dict)
            else {}
        )
        resume_extraction = _has_reusable_document_extraction(
            existing_doc,
            source_etag=source_etag,
            artifact_run_id=artifact_run_id,
            force_fresh=force_fresh,
        )
        if _has_reusable_document_artifact(
            existing_doc,
            source_etag=source_etag,
            force_fresh=force_fresh and not resume_extraction,
        ):
            if existing_doc.is_indexed:
                if existing_doc.error_message:
                    existing_doc.error_message = None
                    existing_doc.save(update_fields=["error_message"])
                _update_vdr_document_queue(
                    audit_log_id,
                    file_info,
                    status="cached",
                    document_id=str(existing_doc.id),
                )
                return {
                    "status": "cached",
                    "file": file_name,
                    "document_id": str(existing_doc.id),
                    "artifact_segments": existing_source.get("artifact_segment_count", 0),
                }

            # Artifact inference is already durably complete. Retry only the
            # independent embedding/indexing checkpoint instead of downloading,
            # extracting and generating the document artifact again.
            if delivery_cancelled():
                return {"status": "cancelled", "file": file_name, "reason": "manual termination requested"}
            chunk_count = _vectorize_document_and_capture(
                existing_doc,
                embed_service,
                parent_audit_id=str(audit_log_id or ""),
                celery_task_id=str(self.request.id),
            )
            if chunk_count < 1:
                raise ValueError(f"No retrieval chunks were persisted for {file_name}.")
            _update_vdr_document_queue(
                audit_log_id,
                file_info,
                status="completed",
                document_id=str(existing_doc.id),
            )
            return {
                "status": "success",
                "file": file_name,
                "document_id": str(existing_doc.id),
                "artifact_segments": existing_source.get("artifact_segment_count", 0),
                "artifact_reused": True,
            }

            
        # Determine document type
        doc_type = DocumentType.OTHER
        name_lower = file_name.lower()
        if any(k in name_lower for k in ['financial', 'mis', 'model', 'projection']): 
            doc_type = DocumentType.FINANCIALS
        elif any(k in name_lower for k in ['legal', 'sha', 'ssa', 'term sheet']): 
            doc_type = DocumentType.LEGAL
        elif any(k in name_lower for k in ['teaser', 'deck', 'pitch', 'im']): 
            doc_type = DocumentType.PITCH_DECK

        if resume_extraction:
            doc = existing_doc
            extracted_text = (doc.extracted_text or doc.normalized_text or "").strip()
            normalized_text = (doc.normalized_text or doc.extracted_text or "").strip()
            transcription_status = doc.transcription_status
            extraction = {
                "mode": doc.extraction_mode,
                "transcription_status": transcription_status,
                "quality_flags": existing_source.get("quality_flags") or [],
                "render_metadata": existing_source.get("render_metadata") or {},
                "structured_data": doc.extraction_manifest or {},
            }
            doc_type = doc.document_type
            logger.info(
                "Resuming exact extraction checkpoint for %s in artifact run %s.",
                file_name,
                artifact_run_id,
            )
        else:
            if delivery_cancelled():
                return {"status": "cancelled", "file": file_name, "reason": "manual termination requested"}
            if higher_priority_work_is_waiting():
                raise DocumentArtifactYielded(
                    "Higher-priority AI work is waiting; yielding before VDR extraction."
                )

            content = graph_service.get_drive_item_content(user_email, file_id, drive_id=drive_id)

            if delivery_cancelled():
                return {"status": "cancelled", "file": file_name, "reason": "manual termination requested"}

            extraction = doc_processor.get_evidence_extraction_result(content, file_name)
            extracted_text = (extraction.get("raw_extracted_text") or extraction.get("text") or "").strip()
            normalized_text = (extraction.get("normalized_text") or extraction.get("text") or extracted_text).strip()
            reported_transcription_status = extraction.get("transcription_status")
            transcription_status = (
                TranscriptionStatus.COMPLETE
                if normalized_text and reported_transcription_status not in {TranscriptionStatus.PARTIAL, TranscriptionStatus.FAILED}
                else TranscriptionStatus.PARTIAL
                if normalized_text
                else TranscriptionStatus.FAILED
            )

            if delivery_cancelled():
                return {"status": "cancelled", "file": file_name, "reason": "manual termination requested"}

            initial_analysis_status, initial_analysis_reason = _resolve_initial_analysis_status(deal, file_id, file_name)
            doc = existing_doc or DealDocument(deal=deal, onedrive_id=file_id)
            doc.title = file_name
            doc.file_url = source_url or doc.file_url
            doc.document_type = doc_type
            doc.extracted_text = extracted_text
            doc.normalized_text = normalized_text
            doc.extraction_manifest = extraction.get("structured_data") or {}
            doc.is_indexed = False
            doc.is_ai_analyzed = False
            doc.initial_analysis_status = initial_analysis_status
            doc.initial_analysis_reason = initial_analysis_reason
            doc.extraction_mode = extraction.get("mode")
            doc.transcription_status = transcription_status
            doc.chunking_status = ChunkingStatus.NOT_CHUNKED
            doc.error_message = (
                str(extraction.get("error") or transcription_status)
                if transcription_status == TranscriptionStatus.FAILED or not normalized_text
                else None
            )
            doc.last_transcribed_at = timezone.now() if normalized_text else None
            doc.save()

            _record_document_extraction_audit(
                doc,
                extraction,
                parent_audit_id=str(audit_log_id or ""),
                celery_task_id=str(self.request.id),
            )

        if transcription_status == TranscriptionStatus.FAILED or not normalized_text:
            raise ValueError(
                f"Full extraction was not completed for {file_name}: {extraction.get('error') or transcription_status}"
            )

        # Spreadsheet processors retain a structured cell manifest. Persist and
        # analyze its coordinate-aware compact rendering so styled-but-empty rows
        # and whitespace-only cells never become document evidence or subdivisions.
        compact_normalized_text = DocumentArtifactService.normalize_source_text(
            file_name=doc.title,
            extracted_text=normalized_text,
            extraction_manifest=doc.extraction_manifest or {},
        )
        if compact_normalized_text != normalized_text:
            normalized_text = compact_normalized_text
            doc.normalized_text = normalized_text
            doc.save(update_fields=["normalized_text"])

        if normalized_text:
            artifact_source_metadata = {
                **(existing_source if resume_extraction else {}),
                "artifact_run_id": artifact_run_id,
                "celery_task_id": str(self.request.id),
                "vdr_parent_audit_id": str(audit_log_id or ""),
                **({"vdr_dispatch_generation": int(queue_generation)} if queue_generation is not None else {}),
                "source_id": str(doc.id),
                "source_file_id": file_id,
                "source_drive_id": drive_id,
                "source_path": file_info.get("path") or "",
                "source_url": source_url,
                "source_etag": source_etag,
                "source_size": file_info.get("size"),
                "source_last_modified": file_info.get("lastModifiedDateTime"),
                "quality_flags": extraction.get("quality_flags") or [],
                "render_metadata": extraction.get("render_metadata") or {},
            }
            if not resume_extraction:
                artifact_source_metadata = DocumentArtifactService.begin_document_artifact_run(
                    doc,
                    artifact_source_metadata,
                    extraction_manifest=doc.extraction_manifest or {},
                )

            def persist_segment_progress(completed: int, total: int) -> None:
                """Expose durable per-segment progress without replacing the checkpoint."""
                stored = DealDocument.objects.filter(pk=doc.pk).values_list(
                    "evidence_json", flat=True,
                ).first()
                if not isinstance(stored, dict):
                    return
                stored_metadata = dict(stored.get("source_metadata") or {})
                if (
                    stored_metadata.get("artifact_run_id")
                    and str(stored_metadata.get("artifact_run_id")) != str(artifact_run_id)
                ):
                    return
                previous = int(stored_metadata.get("artifact_segments_completed") or 0)
                if completed <= previous and int(stored_metadata.get("artifact_segment_count") or 0) == total:
                    return
                stored_metadata.update({
                    "artifact_segment_count": total,
                    "artifact_segments_completed": max(previous, completed),
                })
                checkpoint = dict(stored)
                checkpoint["source_metadata"] = stored_metadata
                DealDocument.objects.filter(pk=doc.pk).update(evidence_json=checkpoint)

            artifact = DocumentArtifactService.build_document_artifact(
                file_name=doc.title,
                extracted_text=normalized_text,
                document_type=doc.document_type,
                extraction_mode=doc.extraction_mode,
                ai_service=ai_service,
                source_metadata=artifact_source_metadata,
                cancel_check=delivery_cancelled,
                yield_check=higher_priority_work_is_waiting,
                segment_progress=persist_segment_progress,
                force_fresh=force_fresh,
                extraction_manifest=doc.extraction_manifest or {},
            )
            if delivery_cancelled() or not DealDocument.objects.filter(pk=doc.pk).exists():
                return {
                    "status": "cancelled",
                    "file": file_name,
                    "reason": "VDR source was cancelled or removed during artifact processing.",
                }
            DocumentArtifactService.persist_artifact(doc, artifact)
            # Artifact completeness and source coverage are separate concerns.
            # A text-backed PDF can have a complete evidence artifact while its
            # transcription remains partial because embedded images were not
            # interpreted. Keep that warning visible, but index the available
            # evidence and let readiness/report controls describe the gap.
            if DocumentArtifactService.artifact_status(doc.evidence_json) != DocumentArtifactService.STATUS_COMPLETE:
                raise ValueError(
                    f"Complete document artifact was not produced for {file_name}; cached segments will be reused on retry."
                )
        
        # Vectorize for RAG
        if normalized_text and len(normalized_text.strip()) > 50 and not delivery_cancelled():
            chunk_count = _vectorize_document_and_capture(
                doc,
                embed_service,
                parent_audit_id=str(audit_log_id or ""),
                celery_task_id=str(self.request.id),
            )
            if chunk_count < 1:
                raise ValueError(f"No retrieval chunks were persisted for {file_name}.")
            
        artifact_source = (
            doc.evidence_json.get("source_metadata", {})
            if isinstance(doc.evidence_json, dict)
            else {}
        )
        _update_vdr_document_queue(
            audit_log_id,
            file_info,
            status="completed",
            document_id=str(doc.id),
        )
        if doc.error_message:
            doc.error_message = None
            doc.save(update_fields=["error_message"])
        return {
            "status": "success",
            "file": file_name,
            "document_id": str(doc.id),
            "artifact_segments": artifact_source.get("artifact_segment_count", 0),
        }
        
    except DocumentArtifactCancelled as e:
        logger.info("Cancelled artifact processing for %s: %s", file_name, e)
        if durable_delivery_superseded():
            return {"status": "stale", "file": file_name, "reason": "Superseded VDR delivery."}
        _update_vdr_document_queue(audit_log_id, file_info, status="cancelled", error=str(e))
        return {"status": "cancelled", "file": file_name, "reason": str(e)}
    except DocumentArtifactYielded as e:
        logger.info("Yielding VDR document %s for higher-priority AI work", file_name)
        _update_vdr_document_queue(audit_log_id, file_info, status="queued")
        if queue_generation is not None:
            return {"status": "yielded", "file": file_name, "reason": str(e)}
        retry_queue = _document_retry_queue(
            self.request,
            durable_delivery=queue_generation is not None,
        )
        raise self.retry(
            exc=e,
            countdown=max(1, int(getattr(settings, "VDR_INTERACTIVE_YIELD_RETRY_SECONDS", 5))),
            queue=retry_queue,
        )
    except Exception as e:
        logger.error(f"Error processing {file_name}: {str(e)}")
        DealDocument.objects.filter(deal_id=deal_id, onedrive_id=file_id).update(
            error_message=str(e)[:4000],
        )
        if durable_delivery_superseded():
            return {"status": "stale", "file": file_name, "reason": "Superseded VDR delivery."}
        if failure_retries < 3:
            _update_vdr_document_queue(audit_log_id, file_info, status="retrying", error=str(e))
            retry_kwargs = {
                **(self.request.kwargs or {}),
                "failure_retries": failure_retries + 1,
            }
            raise self.retry(
                exc=e,
                countdown=min(60, 5 * (2 ** failure_retries)),
                kwargs=retry_kwargs,
                queue=_document_retry_queue(
                    self.request,
                    durable_delivery=queue_generation is not None,
                ),
            )
        _update_vdr_document_queue(audit_log_id, file_info, status="failed", error=str(e))
        return {"status": "failed", "file": file_name, "error": str(e)}


def _compact_document_artifact(doc: DealDocument) -> dict:
    artifact = DocumentArtifactService.artifact_from_document(doc)
    artifact.pop("normalized_text", None)
    artifact.pop("reasoning", None)
    return artifact


def synthesize_complete_deal_analysis(
    deal: Deal,
    audit_log,
    *,
    allow_gaps: bool = False,
    force_regenerate: bool = False,
) -> DealAnalysis:
    """Retrieve section-specific indexed evidence and persist a complete IC report."""
    from ai_orchestrator.services.ai_processor import AIProcessorService
    from ai_orchestrator.services.report_section_evidence import ICReportSectionEvidenceService
    from ai_orchestrator.services.report_sections import ICReportSectionService
    from microsoft.services.email_ingestion_review import deal_email_evidence_gaps
    all_docs = list(deal.documents.all().order_by("title", "id"))
    ready_docs = [doc for doc in all_docs if DocumentArtifactService.artifact_complete(doc)]
    missing_docs = [doc for doc in all_docs if not DocumentArtifactService.artifact_complete(doc)]
    source_gaps = deal_email_evidence_gaps(deal)
    if not ready_docs:
        raise ValueError("The report cannot start because this deal has no complete DealDocument artifacts.")
    if (missing_docs or source_gaps) and not allow_gaps:
        raise ValueError(
            "The report cannot start without gap acknowledgement "
            f"({len(ready_docs)} ready documents, {len(missing_docs) + len(source_gaps)} evidence gaps). "
            "Use Build with gaps to explicitly continue."
        )
    docs = ready_docs

    log_worker_event(
        audit_log,
        f"Preparing section-specific semantic retrieval across {len(docs)} indexed documents...",
        status="PROCESSING",
    )
    section_evidence = ICReportSectionEvidenceService(deal=deal, documents=docs)

    document_evidence = [_compact_document_artifact(doc) for doc in docs]
    input_files = [
        {
            "file_id": doc.onedrive_id or str(doc.id),
            "file_name": doc.title,
            "document_id": str(doc.id),
            "transcription_status": doc.transcription_status,
            "artifact_status": DocumentArtifactService.artifact_status(doc),
        }
        for doc in docs
    ]
    latest = deal.analyses.order_by("-version").first()
    previous_snapshot = (
        (latest.analysis_json or {}).get("canonical_snapshot")
        if latest and isinstance(latest.analysis_json, dict)
        else None
    )
    deal_model_data = {
        field: getattr(deal, field)
        for field in (
            "title", "industry", "sector", "funding_ask", "funding_ask_for",
            "priority", "city", "state", "country", "comments", "deal_details",
            "company_details", "reasons_for_passing", "bank_name",
            "primary_contact_name", "priority_rationale", "is_female_led",
            "management_meeting", "business_proposal_stage", "ic_stage",
        )
        if getattr(deal, field, None) not in (None, "")
    }
    analysis_kind = AnalysisKind.INITIAL if not latest else AnalysisKind.SUPPLEMENTAL
    normalized = _normalize_synthesis_result(
        {"deal_model_data": deal_model_data, "analyst_report": ""},
        analysis_kind=analysis_kind,
        document_evidence=document_evidence,
        analysis_input_files=input_files,
        failed_files=[
            {
                "file_id": doc.onedrive_id or str(doc.id),
                "file_name": doc.title,
                "reason": f"Artifact status: {DocumentArtifactService.artifact_status(doc)}",
            }
            for doc in missing_docs
        ] + [
            {
                "file_id": gap["source_id"],
                "file_name": gap["title"],
                "reason": gap["error"],
                "source_kind": gap["source_kind"],
                "source_url": gap.get("source_url"),
            }
            for gap in source_gaps
        ],
        documents_analyzed=[doc.title for doc in docs],
        previous_snapshot=previous_snapshot,
    )
    normalized.setdefault("metadata", {}).update({
        "evidence_coverage": {
            "documents_discovered": len(all_docs),
            "documents_in_report": 0,
            "documents_with_gaps": [str(doc.id) for doc in missing_docs],
            "email_sources_with_gaps": source_gaps,
            "allow_gaps": allow_gaps,
            "all_document_chunks_processed": False,
            "context_strategy": "section-specific hybrid pgvector and full-text retrieval",
        },
        "audit_log_id": str(audit_log.id),
    })
    ai_service = AIProcessorService()
    normalized["analyst_report"] = ICReportSectionService.complete(
        ai_service=ai_service,
        report="",
        evidence="",
        analysis=normalized,
        source_id=str(audit_log.id),
        progress=lambda message: log_worker_event(audit_log, message, status="PROCESSING"),
        evidence_for_section=section_evidence.retrieve,
        source_type="vdr_report_section",
        context_label_prefix="VDR report section",
        max_tokens=int(getattr(settings, "VDR_REPORT_SECTION_MAX_TOKENS", 16_384)),
        max_input_tokens=int(getattr(settings, "VDR_REPORT_SECTION_INPUT_TOKENS", 40_960)),
        force_regenerate=force_regenerate,
    )
    retrieval_stats = normalized["metadata"]["evidence_coverage"]
    retrieval_stats.update({
        "documents_in_report": len(section_evidence.covered_document_ids),
        "all_indexed_documents_retrieved": (
            section_evidence.covered_document_ids == {str(doc.id) for doc in docs}
        ),
        "section_count": len(section_evidence.section_stats),
        "section_chunk_selections": section_evidence.total_selected_chunks,
        "sections": section_evidence.section_stats,
    })
    normalized["canonical_snapshot"] = DealCreationService.build_canonical_snapshot(
        normalized,
        previous_snapshot=previous_snapshot,
        analysis_kind=analysis_kind,
    )

    analysis = DealAnalysis.objects.create(
        deal=deal,
        version=(latest.version + 1) if latest else 1,
        analysis_kind=normalized.get("analysis_kind") or analysis_kind,
        thinking="",
        ambiguities=normalized.get("metadata", {}).get("ambiguous_points", []),
        analysis_json=normalized,
    )
    DealCreationService.apply_analysis_to_deal(
        deal,
        normalized,
        overwrite=False,
        source_id=f"analysis:{analysis.id}",
        overwrite_ai_owned=True,
        report_only=True,
    )
    deal.documents.filter(id__in=[doc.id for doc in docs]).update(is_ai_analyzed=True)
    return analysis


def _durable_report_foundation(deal: Deal, audit_log, *, allow_gaps: bool) -> tuple[dict, list, object, object]:
    """Build the shared report state without issuing any model request."""
    from microsoft.services.email_ingestion_review import deal_email_evidence_gaps

    all_docs = list(deal.documents.all().order_by("title", "id"))
    ready_docs = [doc for doc in all_docs if DocumentArtifactService.artifact_complete(doc)]
    missing_docs = [doc for doc in all_docs if not DocumentArtifactService.artifact_complete(doc)]
    source_gaps = deal_email_evidence_gaps(deal)
    if not ready_docs:
        raise ValueError("The report cannot start because this deal has no complete DealDocument artifacts.")
    if (missing_docs or source_gaps) and not allow_gaps:
        raise ValueError(
            "The report cannot start without gap acknowledgement "
            f"({len(ready_docs)} ready documents, {len(missing_docs) + len(source_gaps)} evidence gaps)."
        )
    latest = deal.analyses.order_by("-version").first()
    previous_snapshot = (
        (latest.analysis_json or {}).get("canonical_snapshot")
        if latest and isinstance(latest.analysis_json, dict) else None
    )
    model_fields = (
        "title", "industry", "sector", "funding_ask", "funding_ask_for", "priority",
        "city", "state", "country", "comments", "deal_details", "company_details",
        "reasons_for_passing", "bank_name", "primary_contact_name", "priority_rationale",
        "is_female_led", "management_meeting", "business_proposal_stage", "ic_stage",
    )
    analysis_kind = AnalysisKind.INITIAL if not latest else AnalysisKind.SUPPLEMENTAL
    normalized = _normalize_synthesis_result(
        {"deal_model_data": {
            field: getattr(deal, field) for field in model_fields
            if getattr(deal, field, None) not in (None, "")
        }, "analyst_report": ""},
        analysis_kind=analysis_kind,
        document_evidence=[_compact_document_artifact(doc) for doc in ready_docs],
        analysis_input_files=[{
            "file_id": doc.onedrive_id or str(doc.id), "file_name": doc.title,
            "document_id": str(doc.id), "transcription_status": doc.transcription_status,
            "artifact_status": DocumentArtifactService.artifact_status(doc),
        } for doc in ready_docs],
        failed_files=[{
            "file_id": doc.onedrive_id or str(doc.id), "file_name": doc.title,
            "reason": f"Artifact status: {DocumentArtifactService.artifact_status(doc)}",
        } for doc in missing_docs] + [{
            "file_id": gap["source_id"], "file_name": gap["title"], "reason": gap["error"],
            "source_kind": gap["source_kind"], "source_url": gap.get("source_url"),
        } for gap in source_gaps],
        documents_analyzed=[doc.title for doc in ready_docs],
        previous_snapshot=previous_snapshot,
    )
    normalized.setdefault("metadata", {}).update({
        "audit_log_id": str(audit_log.id),
        "evidence_coverage": {
            "documents_discovered": len(all_docs), "documents_in_report": 0,
            "documents_with_gaps": [str(doc.id) for doc in missing_docs],
            "email_sources_with_gaps": source_gaps, "allow_gaps": allow_gaps,
            "all_document_chunks_processed": False,
            "context_strategy": "section-specific hybrid pgvector and full-text retrieval",
        },
    })
    return normalized, ready_docs, latest, previous_snapshot


@shared_task
def coordinate_vdr_queue():
    from deals.services.vdr_queue import dispatch
    return dispatch()


@shared_task
def reconcile_vdr_queue():
    from deals.services.vdr_queue import reconcile
    return reconcile()


@shared_task
def vdr_unit_completed(result, audit_log_id: str, task_id: str, generation: int, unit_key: str):
    from deals.services.vdr_queue import unit_finished
    safe_result = result if isinstance(result, dict) else {"status": "failed", "error": str(result)}
    return {"accepted": unit_finished(
        audit_log_id, task_id=task_id, generation=generation, unit_key=unit_key, result=safe_result,
    )}


@shared_task(bind=True, max_retries=2, acks_late=True, reject_on_worker_lost=True)
def finalize_durable_vdr_indexing(self, audit_log_id: str):
    """Fill deal fields before a durable indexing job becomes terminal."""
    from ai_orchestrator.models import AIAuditLog
    from deals.services import vdr_queue
    from deals.services.deal_synthesis import DealSynthesisService

    audit = AIAuditLog.objects.get(id=audit_log_id)
    metadata = dict(audit.source_metadata or {})
    if metadata.get("queue_state") == "completed":
        return {
            "status": "completed",
            "analysis_id": metadata.get("field_synthesis_analysis_id"),
            "idempotent_replay": True,
        }
    if metadata.get("cancel_requested"):
        return {"status": "cancelled"}

    document_ids = [
        str(item.get("document_id"))
        for item in metadata.get("document_queue") or []
        if item.get("status") in {"completed", "cached"} and item.get("document_id")
    ]
    try:
        deal = Deal.objects.get(id=audit.source_id)
        synthesis = DealSynthesisService.run(
            deal,
            batch_key=f"vdr-indexing:{audit.id}",
            source_type="onedrive_folder",
            required_document_ids=document_ids,
            parent_audit_log_id=str(audit.id),
        )
        analysis = synthesis["analysis"]
        financial = synthesis["financial"]
        with transaction.atomic():
            audit = AIAuditLog.objects.select_for_update().get(id=audit_log_id)
            metadata = dict(audit.source_metadata or {})
            audit.status = "COMPLETED"
            audit.is_success = True
            audit.error_message = ""
            audit.completed_at = timezone.now()
            audit.source_metadata = {
                **metadata,
                "queue_state": "completed",
                "workflow_stage": "artifacts_ready",
                "field_synthesis_status": "completed",
                "field_synthesis_analysis_id": str(analysis.id),
                "financial_synthesis_status": financial["status"],
                "financial_synthesis_summary": financial.get("summary") or {},
                "financial_synthesis_warning": financial.get("warning"),
                "analysis_confirmation_required": True,
            }
            audit.save(update_fields=[
                "status", "is_success", "error_message", "completed_at", "source_metadata",
            ])
            Deal.objects.filter(id=audit.source_id).update(
                processing_status="completed", processing_error=None,
            )
        broadcast_audit_log_update(audit, event_type="terminal", done=True)
        vdr_queue.kick()
        return {"status": "completed", "analysis_id": str(analysis.id)}
    except Exception as exc:
        if (
            not isinstance(exc, ContextBudgetExceeded)
            and self.request.retries < self.max_retries
        ):
            AIAuditLog.objects.filter(id=audit_log_id).update(
                error_message=f"Deal field synthesis retry pending: {exc}",
                source_metadata={
                    **metadata,
                    "queue_state": "field_synthesis_retry",
                    "workflow_stage": "field_synthesis_retry",
                    "field_synthesis_status": "retrying",
                },
            )
            raise self.retry(exc=exc, countdown=15 * (self.request.retries + 1))
        AIAuditLog.objects.filter(id=audit_log_id).update(
            status="FAILED",
            is_success=False,
            error_message=str(exc),
            completed_at=timezone.now(),
            source_metadata={
                **metadata,
                "queue_state": "failed",
                "workflow_stage": "field_synthesis_failed",
                "field_synthesis_status": "failed",
            },
        )
        Deal.objects.filter(id=audit.source_id).update(
            processing_status="failed",
            processing_error=f"Documents were indexed, but deal fields could not be filled: {exc}",
        )
        failed_audit = AIAuditLog.objects.get(id=audit_log_id)
        broadcast_audit_log_update(failed_audit, event_type="terminal", done=True)
        vdr_queue.kick()
        raise


@shared_task(
    bind=True, max_retries=2, soft_time_limit=0, time_limit=0,
    acks_late=True, reject_on_worker_lost=True,
)
def synthesize_vdr_report_deal(self, audit_log_id: str, queue_generation: int):
    """Complete durable deal synthesis before this deal's report sections start."""
    from ai_orchestrator.models import AIAuditLog
    from deals.services import vdr_queue
    from deals.services.deal_synthesis import DealSynthesisService
    task_id=str(self.request.id)
    if not vdr_queue.delivery_is_current(audit_log_id,task_id=task_id,generation=queue_generation,unit_key='Deal synthesis'):
        return {'status':'stale'}
    vdr_queue.heartbeat(audit_log_id,task_id=task_id,generation=queue_generation,unit_key='Deal synthesis',
        worker_id=os.getenv('RAILWAY_DEPLOYMENT_ID') or str(getattr(self.request,'hostname','')))
    vdr_queue.start_heartbeat(audit_log_id,task_id=task_id,generation=queue_generation,unit_key='Deal synthesis')
    audit=AIAuditLog.objects.get(id=audit_log_id)
    try:
        deal=Deal.objects.get(id=audit.source_id)
        _,documents,_,_=_durable_report_foundation(deal,audit,allow_gaps=bool((audit.source_metadata or {}).get('allow_gaps')))
        result=DealSynthesisService.run(deal,batch_key=f'vdr-report-fields:{audit_log_id}',source_type='confirmed_report',
            required_document_ids=[str(d.id) for d in documents],parent_audit_log_id=audit_log_id,
            delivery_context={'audit_log_id':audit_log_id,'task_id':task_id,'generation':queue_generation})
        with transaction.atomic():
            audit=AIAuditLog.objects.select_for_update().get(id=audit_log_id)
            if not vdr_queue.delivery_is_current(audit_log_id,task_id=task_id,generation=queue_generation,unit_key='Deal synthesis'):
                return {'status':'stale'}
            audit.source_metadata={**(audit.source_metadata or {}),'queue_state':'queued','workflow_stage':'report_sections',
                'field_synthesis_status':'completed','field_synthesis_analysis_id':str(result['analysis'].id),
                'financial_synthesis_status':result['financial']['status'],'financial_synthesis_warning':result['financial'].get('warning'),
                'current_task_id':None,'current_unit_key':None,'current_unit_type':None,'active_report_units':{}}
            audit.error_message=''
            audit.save(update_fields=['source_metadata','error_message'])
            Deal.objects.filter(id=deal.id).update(processing_status='processing',processing_error=None)
        vdr_queue.kick()
        broadcast_audit_log_update(audit,event_type='progress',done=False)
        return {'status':'completed','analysis_id':str(result['analysis'].id)}
    except Exception as error:
        if not vdr_queue.delivery_is_current(audit_log_id,task_id=task_id,generation=queue_generation,unit_key='Deal synthesis'):
            return {'status':'stale'}
        if self.request.retries < self.max_retries:
            with transaction.atomic():
                audit=AIAuditLog.objects.select_for_update().get(id=audit_log_id)
                audit.source_metadata={**(audit.source_metadata or {}),'field_synthesis_status':'retrying'}
                audit.error_message=f'Deal synthesis retry pending: {error}'
                audit.save(update_fields=['source_metadata','error_message'])
            raise self.retry(exc=error,countdown=15*(self.request.retries+1))
        with transaction.atomic():
            audit=AIAuditLog.objects.select_for_update().get(id=audit_log_id)
            audit.status='FAILED';audit.is_success=False;audit.completed_at=timezone.now();audit.error_message=str(error)
            audit.source_metadata={**(audit.source_metadata or {}),'queue_state':'failed','field_synthesis_status':'failed',
                'current_task_id':None,'current_unit_key':None,'current_unit_type':None}
            audit.save(update_fields=['status','is_success','completed_at','error_message','source_metadata'])
            Deal.objects.filter(id=audit.source_id).update(processing_status='failed',processing_error=str(error))
        vdr_queue.kick()
        broadcast_audit_log_update(audit,event_type='terminal',done=True)
        return {'status':'failed','error':str(error)}


@shared_task(
    bind=True, max_retries=2, soft_time_limit=0, time_limit=0,
    acks_late=True, reject_on_worker_lost=True,
)
def process_vdr_report_section(
    self, deal_id: str, audit_log_id: str, section_title: str, queue_generation: int,
):
    """Generate exactly one canonical report section for a durable VDR job."""
    from ai_orchestrator.models import AIAuditLog
    from ai_orchestrator.services.ai_processor import AIProcessorService
    from ai_orchestrator.services.report_sections import (
        ICReportSectionService,
        ReportSectionCitationError,
        ReportSectionStructureError,
        ReportSectionDegenerateOutputError,
        ReportSectionTooShortError,
        ReportSectionValidationError,
    )
    from deals.services.vdr_queue import delivery_is_current, heartbeat, start_heartbeat

    task_id = str(self.request.id)
    if not delivery_is_current(
        audit_log_id, task_id=task_id, generation=queue_generation, unit_key=section_title,
    ):
        return {"status": "stale", "reason": "Superseded VDR report delivery."}
    heartbeat(
        audit_log_id, task_id=task_id, generation=queue_generation, unit_key=section_title,
        worker_id=(os.getenv("RAILWAY_DEPLOYMENT_ID") or str(getattr(self.request, "hostname", "") or "")),
    )
    start_heartbeat(
        audit_log_id, task_id=task_id, generation=queue_generation, unit_key=section_title,
        worker_id=(os.getenv("RAILWAY_DEPLOYMENT_ID") or str(getattr(self.request, "hostname", "") or "")),
    )
    audit = AIAuditLog.objects.get(id=audit_log_id)
    try:
        deal = Deal.objects.get(id=deal_id)
        analysis, ready_docs, _, _ = _durable_report_foundation(
            deal, audit, allow_gaps=bool((audit.source_metadata or {}).get("allow_gaps")),
        )
        from ai_orchestrator.services.report_section_context import prior_section_context, completed_report_sections
        from ai_orchestrator.services.token_budget import estimate_tokens, report_evidence_budget
        fallback_report = ''
        fallback_analysis = None
        if section_title == 'Executive Summary':
            for saved in deal.analyses.order_by('-version').only('id', 'version', 'analysis_json'):
                payload = saved.analysis_json or {}
                fallback_report = payload.get('analyst_report') or (payload.get('canonical_snapshot') or {}).get('analyst_report') or ''
                if fallback_report:
                    fallback_analysis = saved
                    break
        summary_reports = completed_report_sections(audit.source_metadata or {}, section_title, fallback_report=fallback_report)
        prior_context = prior_section_context(audit.source_metadata or {}, section_title, fallback_report=fallback_report)
        from deals.services.report_coverage import format_review_feedback
        section_feedback = ((audit.source_metadata or {}).get('regeneration_feedback') or {}).get(section_title) or {}
        saved_feedback = format_review_feedback(section_feedback)
        if saved_feedback:
            prior_context += '\n\n<prior_review_feedback>\n'+saved_feedback+'\n</prior_review_feedback>'
        previous_attempt = None
        retry_draft = ""
        if self.request.retries or section_feedback.get('report_audit_id'):
            draft_parent_ids = [str(audit_log_id)]
            if section_feedback.get('report_audit_id'):
                draft_parent_ids.append(str(section_feedback['report_audit_id']))
            previous_attempt = AIAuditLog.objects.filter(
                source_type="vdr_report_section", source_id__in=draft_parent_ids,
                context_label=f"VDR report section: {section_title}", status__in=['FAILED', 'COMPLETED'],
            ).exclude(raw_response='').order_by("-created_at").first()
            if previous_attempt and previous_attempt.raw_response:
                draft = re.split(r"^###\s+Citations\s*$", previous_attempt.raw_response or "", maxsplit=1, flags=re.M)[0]
                draft = re.sub(r"\[(?:R\d+(?:@[^]\n]+)?|\d+)\]", "", draft)
                incomplete_summary = False
                if section_title == 'Executive Summary':
                    from ai_orchestrator.services.executive_summary_format import executive_summary_format_errors
                    incomplete_summary = any('thirteen presentation headings' in error
                                             for error in executive_summary_format_errors(draft))
                if not incomplete_summary:
                    retry_draft = "\n\n<draft_to_expand>\n" + draft + "\n</draft_to_expand>\nThis previous draft is a starting point, not verified evidence. Correct it using the review feedback and current primary evidence. Re-check every claim against the current retrieval blocks and replace its citations. Preserve supported analysis, correct errors, address coverage gaps and expand only where necessary."
        retry_corrections = ""
        if previous_attempt and previous_attempt.error_message:
            error = previous_attempt.error_message[:8000]
            if section_title == 'Executive Summary':
                from ai_orchestrator.services.executive_summary_format import executive_summary_format_errors, executive_summary_output_skeleton
                precise_errors = executive_summary_format_errors(previous_attempt.raw_response or '')
                error = '\n'.join(precise_errors)[:8000] or error
                retry_corrections += ('\n\nRegenerate the complete summary from the ten corresponding report sections. '
                    'A previous response with missing presentation blocks is omitted as a draft. Cover all thirteen blocks in '
                    'the following exact structure, including every final-page table.\n'+executive_summary_output_skeleton())
            retry_corrections += ("\n\n<required_draft_corrections>\nThe supplied draft is rejected, not an approved answer. "
                "Apply this correction before returning a complete replacement: " + error +
                "\nPreserve supported content, but do not return unchanged text that still has this defect. ")
            if 'citation' in error.casefold():
                retry_corrections += ("Insert current retrieval markers beside every source-backed factual trigger. "
                    "For a task table put [Rnnn] in Task / Exact Action or Why It Matters in the existing row; "
                    "names of sections or requested documents are not evidence markers. For financial tables, "
                    "cite the actual row or value cell. Find matching current primary blocks, never guess a rank. ")
            if 'too short' in error.casefold():
                retry_corrections += ("This is legacy length feedback. Word count no longer blocks acceptance. "
                    "Cover the requested themes using supported analysis, but do not pad or rewrite merely to meet a count. ")
            if 'source values do not match' in error.casefold():
                retry_corrections += ("For each rejected metric/period, use its directly cited saved value or a calculation "
                    "whose complete same-period primary inputs are actually supplied. A range description showing "
                    "first and last years does not supply intermediate-year values. Missing COGS components require "
                    "Not provided, not estimates or interpolation. Never copy a PBT cell into EBIT. ")
                retry_corrections += ("Repair every affected period, not only the first example in the error. "
                    "For Operating Expenses, cite a directly reported operating-cost total excluding COGS, "
                    "D&A, finance costs and tax, or derive Gross Profit minus operating EBITDA using "
                    "same-period, same-currency, same-scale inputs on the same reporting basis. If Gross "
                    "Profit is itself derived, cite the Revenue and COGS inputs as well as EBITDA. "
                    "Put all supporting input markers in each derived value's cell and explain the formula "
                    "below the table. A citation to a workbook alone does not establish an operating-cost "
                    "value. Do not invent a balancing expense or substitute total expenses. When compatible "
                    "inputs are unavailable, replace that cell with Not provided and identify the missing "
                    "input. Update dependent calculations and narrative claims to match the corrected cells. ")
            if 'multiple standardized' in error.casefold():
                retry_corrections += ("Return exactly one final Revenue-to-PAT statement. Replace the "
                    "provisional table in place; do not append a corrected main table. Recheck its values "
                    "against primary evidence rather than assuming the last table is correct. Remove "
                    "superseded tables and drafting commentary, and reconcile every surrounding narrative "
                    "figure with the final statement. Supplemental tables on other financial topics may remain. ")
            if 'inconsistent calculations' in error.casefold() or 'arithmetic does not reconcile' in error.casefold():
                retry_corrections += ("Recalculate each rejected expression with the calculator, including the entire power "
                    "expression for IRR/CAGR, then update the scenario table and prose to the same result. ")
                retry_corrections += ("For the statement bridge, calculate operating EBIT from cited unrounded operating "
                    "EBITDA minus depreciation/amortization for each period; PBT is a different metric after finance "
                    "costs and non-operating items. Keep reported EBITDA and operating EBITDA distinct. If the "
                    "reporting basis or an adjustment input is missing, mark the unsupported derived row Not provided "
                    "and describe the gap rather than mixing incompatible rows. ")
            retry_corrections += "\n</required_draft_corrections>"
        evidence_service = __import__(
            "ai_orchestrator.services.report_section_evidence", fromlist=["ICReportSectionEvidenceService"]
        ).ICReportSectionEvidenceService(deal=deal, documents=ready_docs,
            max_tokens=report_evidence_budget(
                context_window=int(getattr(settings, 'CHAT_MODEL_CONTEXT_TOKENS', 65_536)),
                input_budget=int(getattr(settings, 'VDR_REPORT_SECTION_INPUT_TOKENS', 40_960)),
                output_budget=int(getattr(settings, 'VDR_REPORT_SECTION_MAX_TOKENS', 16_384)),
                evidence_budget=int(getattr(settings, 'VDR_REPORT_SECTION_EVIDENCE_TOKENS', 36_000)),
                extra_context=prior_context+'\n\n'+retry_draft+retry_corrections))
        retrieved = evidence_service.retrieve(section_title)
        context = str(retrieved.get("context") or "") if isinstance(retrieved, dict) else str(retrieved or "")
        evidence_metadata = retrieved.get("metadata") if isinstance(retrieved, dict) else None
        if section_title == 'Executive Summary':
            manifest = {item.get('title'): item for item in (audit.source_metadata or {}).get('report_section_queue', [])}
            evidence_metadata = {**(evidence_metadata or {}), 'summary_report_sources': {
                title: {'source': 'current_run' if manifest.get(title, {}).get('status') == 'completed' and not manifest[title].get('reused_from_analysis_id') else 'saved_report',
                        'analysis_id': manifest.get(title, {}).get('reused_from_analysis_id') or (str(fallback_analysis.id) if fallback_analysis else None)}
                for title in summary_reports}}
        citations = retrieved.get("citations") if isinstance(retrieved, dict) else None
        if not context.strip():
            raise ValueError(f"No evidence was retrieved for report section '{section_title}'.")
        if prior_context:
            context += "\n\n" + prior_context
        if self.request.retries:
            validation_feedback = (previous_attempt.error_message or "")[:8000] if previous_attempt else ""
            context = (
                f"{context}\n\n<retry_requirement>\n"
                f"Retry attempt {self.request.retries}. The previous draft failed output validation: {validation_feedback}. "
                "Write a complete section at the length needed by the evidence. Word count is not an acceptance gate. Do not resubmit "
                "the same draft. First correct each reported validation defect in place, "
                "then verify the replacement against the current primary evidence and "
                "the original section instructions. Preserve unaffected supported analysis. "
                "Explain the consequence of each material gap, "
                "excluding source labels and references, without padding, repetition, "
                "or unsupported claims. Cite every factual claim and supported table "
                "row with exact supplied [Rnnn] markers, never filename-only "
                "[IM: filename] labels. Resolve all material analytical themes and "
                "state exact gaps when records are absent.\n"
                "</retry_requirement>"
            )
        if retry_draft:
            context += retry_draft
        context += retry_corrections
        section = ICReportSectionService._generate_section(
            ai_service=AIProcessorService(), evidence=context, analysis=analysis, title=section_title,
            source_id=audit_log_id, evidence_metadata=evidence_metadata,
            citations=citations,
            source_type="vdr_report_section", context_label_prefix="VDR report section",
            max_tokens=int(getattr(settings, "VDR_REPORT_SECTION_MAX_TOKENS", 16_384)),
            max_input_tokens=int(getattr(settings, "VDR_REPORT_SECTION_INPUT_TOKENS", 40_960)),
            vdr_dispatch_generation=queue_generation,
            force_regenerate=bool((audit.source_metadata or {}).get("force_regenerate")),
        )
        if not delivery_is_current(audit_log_id, task_id=task_id, generation=queue_generation, unit_key=section_title):
            return {"status": "stale", "reason": "Superseded VDR report delivery."}
        if section_title == 'Executive Summary':
            from deals.services.executive_summary_financials import align_summary_financials
            key_financials = summary_reports.get('Key Financials', '')
            section = align_summary_financials(section, key_financials)
            generated_audit = AIAuditLog.objects.filter(source_type='vdr_report_section',
                source_id=audit_log_id, source_metadata__report_section=section_title,
                status='COMPLETED').order_by('-created_at').first()
            if generated_audit:
                generated_audit.parsed_json = {**(generated_audit.parsed_json or {}), '_normalized_section': section}
                generated_audit.source_metadata = {**(generated_audit.source_metadata or {}),
                    'financial_chart_basis': 'saved_key_financials_main_table'}
                generated_audit.save(update_fields=['parsed_json', 'source_metadata'])
        if section_title == 'Key Financials':
            from deals.services.key_financials_profile import sync_section
            sync_section(deal, section, audit_log_id)
        return {"status": "completed", "section": section, "evidence_metadata": evidence_metadata}
    except ReportSectionDegenerateOutputError as exc:
        if self.request.retries < self.max_retries:
            ICReportSectionService._mark_prior_rejected_attempts_retried(
                source_type="vdr_report_section", source_id=audit_log_id, title=section_title,
            )
            raise self.retry(exc=exc, countdown=15 * (self.request.retries + 1))
        return {"status": "failed", "error": str(exc)}
    except (ReportSectionTooShortError, ReportSectionCitationError, ReportSectionStructureError) as exc:
        if self.request.retries < self.max_retries:
            ICReportSectionService._mark_prior_rejected_attempts_retried(
                source_type="vdr_report_section", source_id=audit_log_id, title=section_title,
            )
            raise self.retry(exc=exc, countdown=15 * (self.request.retries + 1))
        return {"status": "failed", "error": str(exc)}
    except ReportSectionValidationError as exc:
        return {"status": "failed", "error": str(exc)}
    except Exception as exc:
        if self.request.retries < self.max_retries:
            raise self.retry(exc=exc, countdown=15 * (self.request.retries + 1))
        return {"status": "failed", "error": str(exc)}


def assemble_vdr_report(audit_log_id: str) -> DealAnalysis:
    """Validate and persist a durable report once all section tasks have finished."""
    from ai_orchestrator.models import AIAuditLog
    from ai_orchestrator.prompt_contracts import IC_SECTION_TITLES
    from ai_orchestrator.services.report_sections import ICReportSectionService

    with transaction.atomic():
        audit = AIAuditLog.objects.select_for_update().get(id=audit_log_id)
        metadata = dict(audit.source_metadata or {})
        if metadata.get("queue_state") in {"completed", "failed", "cancelled"}:
            existing_id = metadata.get("analysis_id")
            return DealAnalysis.objects.get(id=existing_id) if existing_id else None
        section_by_title = {
            item.get("title"): item.get("content") for item in metadata.get("report_section_queue") or []
        }
        report = "\n\n".join(str(section_by_title.get(title) or "").strip() for title in IC_SECTION_TITLES)
        if not ICReportSectionService.is_complete(report):
            raise ValueError("The durable report did not produce the exact ordered 11-section contract.")
        deal = Deal.objects.select_for_update().get(id=audit.source_id)
        normalized, docs, latest, previous_snapshot = _durable_report_foundation(
            deal, audit, allow_gaps=bool(metadata.get("allow_gaps")),
        )
        normalized["analyst_report"] = report
        retrieval_sections = [
            {"title": item.get("title"), **(item.get("evidence_metadata") or {})}
            for item in metadata.get("report_section_queue") or []
        ]
        normalized["metadata"]["evidence_coverage"].update({
            "documents_in_report": len(docs), "section_count": len(IC_SECTION_TITLES),
            "all_indexed_documents_retrieved": True,
            "section_chunk_selections": sum(
                int(item.get("selected_chunk_count") or 0) for item in retrieval_sections
            ),
            "sections": retrieval_sections,
        })
        normalized["canonical_snapshot"] = DealCreationService.build_canonical_snapshot(
            normalized, previous_snapshot=previous_snapshot,
            analysis_kind=normalized.get("analysis_kind") or (AnalysisKind.INITIAL if not latest else AnalysisKind.SUPPLEMENTAL),
        )
        analysis = DealAnalysis.objects.create(
            deal=deal, version=(latest.version + 1) if latest else 1,
            analysis_kind=normalized.get("analysis_kind") or AnalysisKind.INITIAL,
            thinking="", ambiguities=normalized.get("metadata", {}).get("ambiguous_points", []),
            analysis_json=normalized,
        )
        DealCreationService.apply_analysis_to_deal(
            deal, normalized, overwrite=False, source_id=f"analysis:{analysis.id}", overwrite_ai_owned=True,
            report_only=True,
        )
        deal.documents.filter(id__in=[doc.id for doc in docs]).update(is_ai_analyzed=True)
        audit.status = "COMPLETED"
        audit.is_success = True
        audit.completed_at = timezone.now()
        audit.source_metadata = {
            **metadata, "queue_state": "completed", "workflow_stage": "analysis_complete",
            "analysis_id": str(analysis.id), "current_task_id": None,
            "current_unit_type": None, "current_unit_key": None,
        }
        audit.save(update_fields=["status", "is_success", "completed_at", "source_metadata"])
        return analysis

@shared_task(bind=True, max_retries=2)
def finalize_folder_background(self, results, deal_id, audit_log_id):
    """
    Callback task to finalize the deal and audit log once all documents are processed.
    """
    logger.info(f"Finalizing VDR Indexing for Deal {deal_id}")
    from ai_orchestrator.models import AIAuditLog
    
    try:
        deal = Deal.objects.get(id=deal_id)
        audit_log = AIAuditLog.objects.get(id=audit_log_id)
        cancellation_message = "Task manually terminated by forensic user."

        if _is_cancel_requested(audit_log_id) or any(r.get('status') == 'cancelled' for r in results):
            if audit_log.status in {"PENDING", "PROCESSING"}:
                _mark_vdr_cancelled(audit_log_id, deal_id, cancellation_message)
            logger.info("VDR indexing cancelled for Deal %s", deal_id)
            return {"processed": 0, "errors": 0, "cancelled": True}

        log_worker_event(
            audit_log,
            f"Finalizer received {len(results or [])} document task results.",
            status="PROCESSING",
        )
        
        errors = [r for r in results if r.get('status') == 'failed']
        processed_count = len([r for r in results if r.get('status') == 'success'])
        cached_count = len([r for r in results if r.get('status') == 'cached'])
        coverage_policy = (audit_log.source_metadata or {}).get(
            'coverage_policy',
        )
        remaining_documents = []
        if coverage_policy == 'selected_documents' and not errors:
            remaining_documents = [
                document
                for document in deal.documents.all()
                if not DocumentArtifactService.artifact_complete(document)
            ]

        field_analysis = None
        if not errors and not remaining_documents:
            from deals.services.deal_synthesis import DealSynthesisService

            batch_document_ids = [
                str(result.get("document_id"))
                for result in results
                if result.get("status") in {"success", "cached"} and result.get("document_id")
            ]
            log_worker_event(
                audit_log,
                "All document jobs are complete. Filling deal fields from indexed evidence.",
                status="PROCESSING",
            )
            synthesis = DealSynthesisService.run(
                deal,
                batch_key=f"vdr-indexing:{audit_log_id}",
                source_type="onedrive_folder",
                required_document_ids=batch_document_ids,
                parent_audit_log_id=str(audit_log.id),
            )
            field_analysis = synthesis["analysis"]

        deal.processing_status = 'completed' if not errors and not remaining_documents else 'failed'
        if errors:
            from deals.services.vdr_failures import vdr_failure_message
            deal.processing_error = vdr_failure_message(errors)
        elif remaining_documents:
            deal.processing_error = (
                f"Selected VDR rerun completed, but {len(remaining_documents)} other "
                "document(s) still need indexing."
            )
        else:
            deal.processing_error = None
        deal.save(update_fields=['processing_status', 'processing_error'])
        
        audit_log.status = 'COMPLETED' if not errors else 'FAILED'
        audit_log.completed_at = timezone.now()
        audit_log.is_success = True if not errors else False
        if errors:
            audit_log.system_prompt = (
                f"Indexed {processed_count} documents and reused {cached_count} cached documents. "
                f"{len(errors)} document(s) failed during VDR processing."
            )
        elif remaining_documents:
            audit_log.system_prompt = (
                f"Indexed {processed_count} documents and reused {cached_count} cached documents. "
                f"{len(remaining_documents)} other document(s) still need indexing."
            )
        else:
            audit_log.system_prompt = (
                f"Indexed {processed_count} documents and reused {cached_count} cached documents. "
                "Deal fields were refreshed from indexed evidence; the full report is waiting for user confirmation."
            )
        audit_log.source_metadata = {
            **(audit_log.source_metadata or {}),
            "queue_state": "completed" if not errors else "failed",
            "workflow_stage": "artifacts_ready" if not errors else "artifact_processing_failed",
            "processed_count": processed_count,
            "cached_count": cached_count,
            "failed_count": len(errors),
            "remaining_document_count": len(remaining_documents),
            "analysis_confirmation_required": not errors and not remaining_documents,
            "field_synthesis_status": "completed" if field_analysis else "not_run",
            "field_synthesis_analysis_id": str(field_analysis.id) if field_analysis else None,
            "financial_synthesis_status": (
                synthesis["financial"]["status"] if field_analysis else "not_run"
            ),
            "financial_synthesis_summary": (
                synthesis["financial"].get("summary") or {} if field_analysis else {}
            ),
            "financial_synthesis_warning": (
                synthesis["financial"].get("warning") if field_analysis else None
            ),
        }
        if errors:
            audit_log.error_message = deal.processing_error
            
        audit_log.save()
        log_worker_event(
            audit_log,
            f"VDR indexing finished: {processed_count} processed, {cached_count} cached, {len(errors)} failed.",
            status=audit_log.status,
            event_type="terminal",
            done=True,
        )
        logger.info(f"Finished VDR Indexing for Deal {deal_id}. Processed {processed_count} files.")
        return {
            "processed": processed_count,
            "cached": cached_count,
            "errors": len(errors),
            "remaining_document_count": len(remaining_documents),
            "analysis_confirmation_required": not errors and not remaining_documents,
            "field_synthesis_analysis_id": str(field_analysis.id) if field_analysis else None,
        }
        
    except Exception as e:
        logger.error(f"Failed to finalize deal {deal_id}: {str(e)}")
        audit_log = AIAuditLog.objects.filter(id=audit_log_id).first()
        if (
            not isinstance(e, ContextBudgetExceeded)
            and self.request.retries < self.max_retries
            and audit_log
            and not _is_cancel_requested(audit_log_id)
        ):
            audit_log.status = "PROCESSING"
            audit_log.is_success = False
            audit_log.error_message = f"Deal field synthesis retry pending: {e}"
            audit_log.source_metadata = {
                **(audit_log.source_metadata or {}),
                "workflow_stage": "field_synthesis_retry",
                "field_synthesis_status": "retrying",
            }
            audit_log.save(update_fields=[
                "status", "is_success", "error_message", "source_metadata",
            ])
            Deal.objects.filter(id=deal_id).update(
                processing_status="processing",
                processing_error=audit_log.error_message,
            )
            raise self.retry(exc=e, countdown=15 * (self.request.retries + 1))
        if audit_log:
            audit_log.status = "FAILED"
            audit_log.is_success = False
            audit_log.error_message = str(e)
            audit_log.completed_at = timezone.now()
            audit_log.save(update_fields=["status", "is_success", "error_message", "completed_at"])
            broadcast_audit_log_update(audit_log, event_type="terminal", done=True)
        Deal.objects.filter(id=deal_id).update(
            processing_status="failed",
            processing_error=str(e),
        )
        raise e

@shared_task(bind=True, max_retries=3)
def process_deal_folder_background(
    self,
    deal_id: str,
    file_tree_map: list,
    user_email: str,
    coverage_policy: str = "all_supported_files",
    resume_cached: bool = False,
    force_fresh: bool = False,
    audit_log_id: str | None = None,
):
    """
    Background task to download and vectorize the supplied files using a chord.
    """
    supported_files = [item for item in file_tree_map if _is_supported_analysis_file(item)]
    unsupported_files = [item for item in file_tree_map if not _is_supported_analysis_file(item)]
    logger.info(
        "Starting VDR background processing for Deal %s with %s supported files (%s unsupported).",
        deal_id,
        len(supported_files),
        len(unsupported_files),
    )
    
    from ai_orchestrator.models import AIAuditLog, AIPersonality, AISkill
    personality = AIPersonality.objects.filter(is_default=True).first()
    
    audit_log = AIAuditLog.objects.filter(id=audit_log_id).first() if audit_log_id else None
    if audit_log and _is_cancel_requested(str(audit_log.id)):
        return {"status": "cancelled", "task_count": 0}
    if audit_log:
        audit_log.status = "PROCESSING"
        audit_log.celery_task_id = str(self.request.id)
        audit_log.source_metadata = {
            **(audit_log.source_metadata or {}),
            "queue_state": "root_active",
            "worker_started_at": timezone.now().isoformat(),
        }
        audit_log.save(update_fields=["status", "celery_task_id", "source_metadata"])
        broadcast_audit_log_update(audit_log)
    else:
        audit_log = AIRuntimeService.create_audit_log(
            source_type='vdr_indexing',
            source_id=deal_id,
            personality=personality,
            status='PROCESSING',
            is_success=False,
            model_used=AIRuntimeService.get_embedding_model(),
            system_prompt=(
                f"Starting {'fresh ' if force_fresh else ''}full extraction, artifact capture and vectorization "
                f"for {len(supported_files)} files."
            ),
            user_prompt=f"Indexing dataroom for deal ID: {deal_id}",
            celery_task_id=self.request.id,
        )

    try:
        deal = Deal.objects.get(id=deal_id)
    except Deal.DoesNotExist:
        logger.error(f"Deal {deal_id} not found. Aborting task.")
        audit_log.status = 'FAILED'
        audit_log.is_success = False
        audit_log.error_message = "Deal not found"
        audit_log.completed_at = timezone.now()
        audit_log.source_metadata = {
            **(audit_log.source_metadata or {}),
            "queue_state": "failed",
        }
        audit_log.save(update_fields=[
            "status", "is_success", "error_message", "completed_at", "source_metadata",
        ])
        broadcast_audit_log_update(audit_log, event_type="terminal", done=True)
        return

    # Update status to processing
    deal.processing_status = 'processing'
    deal.save(update_fields=['processing_status'])

    graph_service = GraphAPIService()
    
    try:
        graph_service.get_access_token(user_email, require_delegated=True)
    except Exception as e:
        logger.error(f"Failed to acquire delegated token for {user_email}: {e}")
        deal.processing_status = 'failed'
        deal.processing_error = f"Authentication Error: {str(e)}"
        deal.save()
        
        audit_log.status = 'FAILED'
        audit_log.is_success = False
        audit_log.error_message = f"Auth Error: {str(e)}"
        audit_log.completed_at = timezone.now()
        audit_log.source_metadata = {
            **(audit_log.source_metadata or {}),
            "queue_state": "failed",
        }
        audit_log.save(update_fields=[
            "status", "is_success", "error_message", "completed_at", "source_metadata",
        ])
        broadcast_audit_log_update(audit_log, event_type="terminal", done=True)
        return

    if _is_cancel_requested(str(audit_log.id)):
        _mark_vdr_cancelled(str(audit_log.id), deal_id, "Task manually terminated by forensic user.")
        return {"status": "cancelled", "task_count": 0}

    # Dispatch chord. A resume keeps each document's previous artifact run
    # scope so completed segment checkpoints can be read from Redis or the
    # completed segment audit records.
    resume_artifact_run_ids = {}
    if resume_cached:
        from ai_orchestrator.models import AIAuditLog

        existing_documents = DealDocument.objects.filter(
            deal_id=deal_id,
            onedrive_id__in=[item.get('id') for item in supported_files if item.get('id')],
        )
        document_by_id = {str(document.id): document for document in existing_documents}
        for document in existing_documents:
            source_metadata = document.evidence_json.get('source_metadata', {}) if isinstance(document.evidence_json, dict) else {}
            artifact_run_id = source_metadata.get('artifact_run_id')
            if artifact_run_id:
                resume_artifact_run_ids[str(document.onedrive_id)] = str(artifact_run_id)

        missing_scope_document_ids = [
            str(document.id)
            for document in existing_documents
            if str(document.onedrive_id) not in resume_artifact_run_ids
        ]
        if missing_scope_document_ids:
            completed_segments = AIAuditLog.objects.filter(
                source_type='document_evidence_segment',
                source_id__in=missing_scope_document_ids,
                status='COMPLETED',
                is_success=True,
            ).order_by('-completed_at')
            for segment_audit in completed_segments:
                metadata = segment_audit.source_metadata or {}
                artifact_run_id = metadata.get('artifact_run_id') or metadata.get('vdr_parent_audit_id')
                document = document_by_id.get(str(segment_audit.source_id))
                if artifact_run_id and document and str(document.onedrive_id) not in resume_artifact_run_ids:
                    resume_artifact_run_ids[str(document.onedrive_id)] = str(artifact_run_id)

    tasks = [
        process_single_document_async.s(
            f,
            deal_id,
            user_email,
            False,
            str(audit_log.id),
            resume_artifact_run_ids.get(str(f.get('id'))),
            force_fresh,
        )
        for f in supported_files
    ]
    callback = finalize_folder_background.s(deal_id, str(audit_log.id))
    _, _, child_task_ids, callback_task_id = _prepare_vdr_task_ids(tasks, callback)
    document_queue = []
    existing_queue = {
        str(item.get("source_file_id") or ""): dict(item)
        for item in (audit_log.source_metadata or {}).get("document_queue") or []
    }
    for file_info, child_task_id in zip(supported_files, child_task_ids):
        source_file_id = str(file_info.get("id") or "")
        entry = existing_queue.get(source_file_id, {
            "source_file_id": source_file_id,
            "name": file_info.get("name") or "Untitled document",
            "path": file_info.get("path") or "",
            "size": file_info.get("size"),
        })
        entry.update({"status": "queued", "celery_task_id": child_task_id})
        document_queue.append(entry)
    audit_log.source_metadata = {
        **(audit_log.source_metadata or {}),
        "queue_state": "documents_dispatched",
        "child_task_ids": child_task_ids,
        "callback_task_id": callback_task_id,
        "document_limit": None,
        "requested_task_count": len(file_tree_map),
        "task_count": len(tasks),
        "unsupported_file_count": len(unsupported_files),
        "unsupported_files": [item.get("name") for item in unsupported_files],
        "coverage_policy": coverage_policy,
        "resume_cached": resume_cached,
        "force_fresh": force_fresh,
        "document_queue": document_queue,
    }
    audit_log.save(update_fields=["source_metadata"])
    log_worker_event(
        audit_log,
        f"Queued {len(tasks)} document tasks; each segment will wait for the single inference lease before calling llama.cpp.",
        status="PROCESSING",
    )
    chord(tasks)(callback)
    
    logger.info(f"Dispatched chord with {len(tasks)} tasks for Deal {deal_id}")
    return {"status": "dispatched", "task_count": len(tasks)}


@shared_task(bind=True, max_retries=2, soft_time_limit=0, time_limit=0)
def generate_vdr_analysis_async(
    self,
    deal_id: str,
    audit_log_id: str,
    allow_gaps: bool = False,
    force_regenerate: bool = False,
):
    """Generate a new report version after a user confirms the deal evidence set."""
    from ai_orchestrator.models import AIAuditLog

    audit_log = AIAuditLog.objects.get(id=audit_log_id)
    if _is_cancel_requested(audit_log_id):
        return {"status": "cancelled", "reason": "VDR report workflow is already terminal."}
    try:
        deal = Deal.objects.get(id=deal_id)
        analysis = synthesize_complete_deal_analysis(
            deal,
            audit_log,
            allow_gaps=allow_gaps,
            force_regenerate=force_regenerate,
        )
        if _is_cancel_requested(audit_log_id):
            return {"status": "cancelled", "reason": "VDR report workflow was cancelled."}
        audit_log.status = "COMPLETED"
        audit_log.is_success = True
        audit_log.source_metadata = {
            **(audit_log.source_metadata or {}),
            "workflow_stage": "analysis_complete",
            "analysis_id": str(analysis.id),
        }
        audit_log.completed_at = timezone.now()
        audit_log.save(update_fields=["status", "is_success", "source_metadata", "completed_at"])
        log_worker_event(audit_log, "Confirmed VDR analysis report is complete.", status="COMPLETED", done=True)
        return {"status": "completed", "analysis_id": str(analysis.id)}
    except Exception as exc:
        if _is_cancel_requested(audit_log_id):
            return {"status": "cancelled", "reason": str(exc)}
        if self.request.retries < self.max_retries:
            raise self.retry(exc=exc, countdown=15 * (self.request.retries + 1))
        audit_log.status = "FAILED"
        audit_log.is_success = False
        audit_log.error_message = str(exc)
        audit_log.save(update_fields=["status", "is_success", "error_message"])
        log_worker_event(audit_log, f"VDR report generation failed: {exc}", status="FAILED", done=True)
        raise


@shared_task(bind=True, max_retries=3)
def prepare_linked_folder_vdr_async(
    self,
    deal_id: str,
    folder_id: str,
    drive_id: str,
    user_email: str,
):
    """Resolve a newly linked folder and queue its complete artifact pipeline."""
    from deals.services.folder_analysis import FolderAnalysisService
    from deals.services.vdr_sync import VDRSyncService

    # Older deliveries may still be waiting on the shared low-priority queue.
    # Move OneDrive discovery to the I/O worker before doing any Graph work.
    delivery_info = getattr(self.request, "delivery_info", None) or {}
    routing_key = delivery_info.get("routing_key")
    if routing_key and routing_key != "folder_scan":
        prepare_linked_folder_vdr_async.apply_async(
            kwargs={
                "deal_id": deal_id,
                "folder_id": folder_id,
                "drive_id": drive_id,
                "user_email": user_email,
            },
            queue="folder_scan",
        )
        return {"status": "rerouted", "queue": "folder_scan", "deal_id": deal_id}

    try:
        deal = Deal.objects.get(id=deal_id)
        VDRSyncService.sync_existing_analyses_to_folder(deal, user_email=user_email)
        FolderAnalysisService.persist_folder_tree(
            deal=deal,
            folder_id=folder_id,
            drive_id=drive_id,
            user_email=user_email,
        )
        file_tree = FolderAnalysisService.get_persisted_file_tree_for_deal(deal)
        if not file_tree:
            raise ValueError("The linked folder did not contain any discoverable files.")
        from deals.services import vdr_queue
        if vdr_queue.enabled():
            return FolderAnalysisService._enqueue_vdr_processing(
                deal, file_tree,
                message=f"Queued complete artifact processing for {len(file_tree)} discovered files.",
            )
        task = process_deal_folder_background.apply_async(
            kwargs={
                "deal_id": str(deal.id),
                "file_tree_map": file_tree,
                "user_email": user_email,
            },
            queue="low_priority",
        )
        return {
            "status": "queued",
            "task_id": task.id,
            "message": f"Queued complete artifact processing for {len(file_tree)} discovered files.",
        }
    except Exception as exc:
        if self.request.retries < self.max_retries:
            raise self.retry(exc=exc, countdown=min(60, 5 * (2 ** self.request.retries)))
        Deal.objects.filter(id=deal_id).update(
            processing_status="failed",
            processing_error=f"Folder preparation failed: {exc}",
        )
        raise


def _record_linked_folder_scan_result(
    batch_audit_id: str | None,
    *,
    outcome: str,
    deal_id: str,
    deal_title: str = "",
    file_count: int = 0,
    readable_file_count: int = 0,
    error: str = "",
) -> None:
    """Atomically advance one counts-only linked-folder scan batch."""
    if not batch_audit_id:
        return
    from ai_orchestrator.models import AIAuditLog

    with transaction.atomic():
        batch = AIAuditLog.objects.select_for_update().filter(id=batch_audit_id).first()
        if not batch or batch.status in {"COMPLETED", "FAILED"}:
            return
        metadata = dict(batch.source_metadata or {})
        counter = {
            "completed": "completed_count",
            "failed": "failed_count",
            "skipped": "skipped_count",
        }[outcome]
        metadata[counter] = int(metadata.get(counter) or 0) + 1
        metadata["files_found"] = int(metadata.get("files_found") or 0) + int(file_count or 0)
        metadata["readable_files_found"] = int(metadata.get("readable_files_found") or 0) + int(
            readable_file_count or 0
        )
        metadata["current_deal"] = deal_title or deal_id
        metadata["last_progress_at"] = timezone.now().isoformat()
        if error:
            failures = list(metadata.get("failures") or [])
            failures.append({"deal_id": deal_id, "deal_title": deal_title, "error": error})
            metadata["failures"] = failures[-25:]
        total = int(metadata.get("queued_count") or 0)
        processed = sum(int(metadata.get(key) or 0) for key in (
            "completed_count", "failed_count", "skipped_count",
        ))
        done = processed >= total
        metadata["queue_state"] = (
            "completed_with_errors" if done and int(metadata.get("failed_count") or 0) else
            "completed" if done else "scanning"
        )
        batch.status = "COMPLETED" if done else "PROCESSING"
        batch.is_success = done and not int(metadata.get("failed_count") or 0)
        batch.completed_at = timezone.now() if done else None
        batch.source_metadata = metadata
        batch.save(update_fields=["status", "is_success", "completed_at", "source_metadata"])


@shared_task(bind=True, max_retries=2)
def rescan_linked_deal_folder_async(
    self,
    deal_id: str,
    batch_audit_id: str | None = None,
):
    """Refresh one linked deal's persisted OneDrive tree without running VDR analysis."""
    from deals.services.folder_analysis import FolderAnalysisService
    from microsoft.services.graph_service import DMS_USER_EMAIL

    # Runs queued before folder_scan isolation was deployed are still stored in
    # Redis under low_priority. Move those deliveries to the dedicated worker
    # instead of letting the inference worker perform the Graph traversal.
    delivery_info = getattr(self.request, "delivery_info", None) or {}
    routing_key = delivery_info.get("routing_key")
    if routing_key and routing_key != "folder_scan":
        rescan_linked_deal_folder_async.apply_async(
            kwargs={"deal_id": deal_id, "batch_audit_id": batch_audit_id},
            queue="folder_scan",
        )
        return {"status": "rerouted", "queue": "folder_scan", "deal_id": deal_id}

    try:
        deal = Deal.objects.get(id=deal_id)
        if not deal.source_onedrive_id or not deal.source_drive_id:
            _record_linked_folder_scan_result(
                batch_audit_id, outcome="skipped", deal_id=deal_id, deal_title=deal.title or "",
            )
            return {"status": "skipped", "reason": "folder_not_linked"}

        file_count = FolderAnalysisService.persist_folder_tree(
            deal=deal,
            folder_id=deal.source_onedrive_id,
            drive_id=deal.source_drive_id,
            user_email=DMS_USER_EMAIL,
        )
        deal.refresh_from_db(fields=["folder_readable_file_count"])
        _record_linked_folder_scan_result(
            batch_audit_id,
            outcome="completed",
            deal_id=deal_id,
            deal_title=deal.title or "",
            file_count=file_count,
            readable_file_count=deal.folder_readable_file_count or 0,
        )
        return {
            "status": "completed",
            "deal_id": str(deal.id),
            "file_count": file_count,
        }
    except Deal.DoesNotExist:
        _record_linked_folder_scan_result(
            batch_audit_id, outcome="skipped", deal_id=deal_id,
        )
        return {"status": "skipped", "reason": "deal_not_found"}
    except Exception as exc:
        if self.request.retries < self.max_retries:
            raise self.retry(exc=exc, countdown=min(60, 10 * (2 ** self.request.retries)))
        _record_linked_folder_scan_result(
            batch_audit_id,
            outcome="failed",
            deal_id=deal_id,
            deal_title=locals().get("deal").title if locals().get("deal") else "",
            error=str(exc),
        )
        raise

@shared_task(bind=True)
def analyze_additional_documents_async(self, deal_id: str, document_ids: list, audit_log_id: str):
    """
    Background task for incremental (V2+) deal analysis.
    """
    from .models import Deal, DealDocument
    from ai_orchestrator.models import AIAuditLog
    from ai_orchestrator.services.ai_processor import AIProcessorService
    from ai_orchestrator.services.document_processor import DocumentProcessorService
    from microsoft.services.graph_service import GraphAPIService, DMS_USER_EMAIL
    from django.utils import timezone
    import json

    logger.info(f"Starting incremental analysis for Deal {deal_id}")
    
    try:
        deal = Deal.objects.get(id=deal_id)
        audit_log = AIAuditLog.objects.get(id=audit_log_id)
        audit_log.celery_task_id = self.request.id
        audit_log.status = 'PROCESSING'
        audit_log.save()

        docs = list(DealDocument.objects.filter(id__in=document_ids, deal=deal))
        doc_processor = DocumentProcessorService()
        graph = GraphAPIService()
        embed_service = EmbeddingService()
        diagnostics = []
        prepared_docs = []
        document_evidence = []
        ai_service = AIProcessorService()

        for doc in docs:
            file_diag = {
                "document_id": str(doc.id),
                "file_name": doc.title,
                "selected_for_run": True,
                "used_cached_text": False,
                "transcription_mode": doc.extraction_mode,
                "transcription_status": doc.transcription_status,
                "chunking_status": doc.chunking_status,
                "chunk_count": 0,
                "analysis_included": False,
                "error": None,
            }
            try:
                requires_full_transcription = (
                    not _is_full_transcription(doc)
                    or len((doc.extracted_text or "").strip()) < 50
                )
                if requires_full_transcription and doc.onedrive_id:
                    logger.info(f"[TASK] Performing full document transcription for: {doc.title}")
                    content = graph.get_drive_item_content(
                        user_email=DMS_USER_EMAIL,
                        file_id=doc.onedrive_id,
                        drive_id=deal.source_drive_id,
                    )
                    extraction = doc_processor.get_extraction_result(content, doc.title, page_limit=None)
                    update = _prepare_document_update_from_extraction(extraction, full=True)
                    doc.extracted_text = update["extracted_text"]
                    doc.normalized_text = update["normalized_text"]
                    doc.extraction_mode = update["extraction_mode"]
                    doc.transcription_status = update["transcription_status"]
                    doc.last_transcribed_at = update["last_transcribed_at"]
                    doc.save(update_fields=['extracted_text', 'normalized_text', 'extraction_mode', 'transcription_status', 'last_transcribed_at'])
                else:
                    file_diag["used_cached_text"] = True

                file_diag["transcription_mode"] = doc.extraction_mode
                file_diag["transcription_status"] = doc.transcription_status

                document_text = (doc.normalized_text or doc.extracted_text or "").strip()
                if document_text:
                    DocumentArtifactService.ensure_document_artifact(doc, ai_service=ai_service, force=requires_full_transcription)
                    chunk_count = _vectorize_document_and_capture(
                        doc,
                        embed_service,
                        parent_audit_id=str(audit_log_id or ""),
                        celery_task_id=str(self.request.id),
                    )
                    file_diag["chunk_count"] = chunk_count
                    file_diag["chunking_status"] = doc.chunking_status
                    file_diag["analysis_included"] = True
                    prepared_docs.append(doc)
                    document_evidence.append(DocumentArtifactService.artifact_from_document(doc))
                else:
                    doc.transcription_status = TranscriptionStatus.FAILED
                    doc.save(update_fields=['transcription_status'])
                    file_diag["transcription_status"] = doc.transcription_status
                    file_diag["error"] = "No readable text extracted"
            except Exception as e:
                logger.error(f"Failed to fully transcribe document {doc.title}: {e}")
                doc.transcription_status = TranscriptionStatus.FAILED
                doc.chunking_status = ChunkingStatus.FAILED
                doc.save(update_fields=['transcription_status', 'chunking_status'])
                file_diag["transcription_status"] = doc.transcription_status
                file_diag["chunking_status"] = doc.chunking_status
                file_diag["error"] = str(e)
            diagnostics.append(file_diag)

        if not document_evidence:
            audit_log.status = 'FAILED'
            audit_log.error_message = "No text extracted from selected documents."
            audit_log.source_metadata = {
                **(audit_log.source_metadata or {}),
                "file_diagnostics": diagnostics,
            }
            audit_log.save(update_fields=['status', 'error_message', 'source_metadata'])
            return {"error": "No text extracted"}

        latest_existing_analysis = deal.analyses.order_by("-version", "-created_at").first()
        latest_existing_payload = (
            latest_existing_analysis.analysis_json
            if latest_existing_analysis and isinstance(latest_existing_analysis.analysis_json, dict)
            else {}
        )
        existing_canonical_snapshot = latest_existing_payload.get("canonical_snapshot") or {}
        existing_summary = (existing_canonical_snapshot.get("analyst_report") or deal.deal_summary or "")
        
        # Calculate next version from existing analyses
        from .models import DealAnalysis
        latest_analysis = deal.analyses.order_by('-version').first()
        current_version = (latest_analysis.version + 1) if latest_analysis else 2

        supporting_raw_chunks = DocumentArtifactService.build_supporting_raw_chunks(document_evidence)
        result = ai_service.process_content(
            content="Generate a supplemental analysis focused only on the supplied new document evidence and raw chunks.",
            skill_name="vdr_incremental_analysis",
            source_type="vdr_incremental_analysis",
            source_id=str(deal.id),
            metadata=_build_synthesis_metadata(
                document_evidence=document_evidence,
                supporting_raw_chunks=supporting_raw_chunks,
                extra={
                'audit_log_id': str(audit_log.id),
                'existing_summary': existing_summary,
                'existing_canonical_snapshot': json.dumps(existing_canonical_snapshot, default=str),
                'version_num': current_version
                },
            )
        )

        analysis = {}
        raw_thinking = ""
        if isinstance(result, dict) and 'parsed_json' in result:
            analysis = result['parsed_json']
            raw_thinking = result.get('thinking', '')
        else:
            analysis = result
            raw_thinking = analysis.get('thinking', '') if isinstance(analysis, dict) else ""

        if analysis and "error" not in analysis:
            normalized_analysis = _normalize_synthesis_result(
                analysis,
                previous_snapshot=existing_canonical_snapshot,
                analysis_kind=AnalysisKind.SUPPLEMENTAL,
                document_evidence=document_evidence,
                documents_analyzed=[doc.title for doc in prepared_docs if doc.title],
                analysis_input_files=[
                    {
                        "file_id": str(doc.onedrive_id or doc.id),
                        "file_name": doc.title,
                    }
                    for doc in prepared_docs
                ],
                failed_files=[],
            )
            # Create a NEW DealAnalysis record for this version
            DealAnalysis.objects.create(
                deal=deal,
                version=current_version,
                analysis_kind=AnalysisKind.SUPPLEMENTAL,
                thinking=raw_thinking,
                ambiguities=normalized_analysis.get('metadata', {}).get('ambiguous_points', []),
                analysis_json=normalized_analysis
            )

            DealCreationService.apply_analysis_to_deal(
                deal,
                normalized_analysis,
                overwrite=False,
                overwrite_themes=True,
            )
            DealDocument.objects.filter(id__in=[doc.id for doc in prepared_docs]).update(is_ai_analyzed=True)
            _sync_deal_extracted_text_for_documents(deal, prepared_docs)
            
            audit_log.status = 'COMPLETED'
            audit_log.is_success = True
            audit_log.source_metadata = {
                **(audit_log.source_metadata or {}),
                "file_diagnostics": diagnostics,
            }
            audit_log.save(update_fields=['status', 'is_success', 'source_metadata'])
            return {"status": "success", "version": current_version}
        else:
            error_msg = str(analysis.get('error', 'AI Output invalid'))
            audit_log.status = 'FAILED'
            audit_log.error_message = error_msg
            audit_log.source_metadata = {
                **(audit_log.source_metadata or {}),
                "file_diagnostics": diagnostics,
            }
            audit_log.save(update_fields=['status', 'error_message', 'source_metadata'])
            return {"error": error_msg}

    except Exception as e:
        logger.error(f"Incremental analysis failed: {str(e)}")
        if 'audit_log' in locals():
            audit_log.status = 'FAILED'
            audit_log.error_message = str(e)
            audit_log.save()
        raise e


@shared_task(bind=True)
def process_single_thread_document_async(self, file_info: dict, deal_id: str, user_email: str, audit_log_id: str):
    """
    Atomized task for email thread analysis.
    Downloads, transcribes, normalizes into strict JSON, and returns a file record.
    """
    from ai_orchestrator.models import AIAuditLog
    from microsoft.models import Email
    from ai_orchestrator.services.ai_processor import AIProcessorService
    from ai_orchestrator.services.document_processor import DocumentProcessorService
    from ai_orchestrator.services.embedding_processor import EmbeddingService

    file_name = file_info.get("name") or "unknown_file"
    file_id = file_info.get("id")
    email_id = file_info.get("email_id")
    
    graph = GraphAPIService()
    doc_processor = DocumentProcessorService()
    ai_service = AIProcessorService()
    embed_service = EmbeddingService()
    
    audit_log = AIAuditLog.objects.filter(id=audit_log_id).first()

    try:
        if audit_log:
            log_worker_event(audit_log, f"Processing document: {file_name}", status='PROCESSING')

        extraction = {}
        raw_markdown = ""

        is_body = file_info.get("is_body", False)

        if is_body:
            # OPTIMIZED PATH: Extract text directly from DB/HTML (Zero Loss)
            email = Email.objects.get(id=email_id)
            raw_body = file_info.get("body_delta")
            body_was_preprocessed = raw_body is not None
            if raw_body is None:
                raw_body = email.body_html or email.body_text or email.body_preview or ""
            
            # Pre-clean HTML to save tokens and prevent model confusion
            import re
            def fast_strip_html(text):
                if not text: return ""
                t = re.sub(r'<(style|script)[^>]*>.*?</\1>', '', text, flags=re.DOTALL | re.IGNORECASE)
                t = re.sub(r'<[^>]+>', ' ', t)
                return re.sub(r'\s+', ' ', t).strip()
            
            clean_body = fast_strip_html(raw_body)
            
            if body_was_preprocessed:
                # EmailThreadUnfolder already removed quoted history. Preserve
                # the exact delta; another model pass can drop terse facts or
                # truncate long messages while echoing their content.
                raw_markdown = clean_body
                log_worker_event(audit_log, f"Using deterministic reply delta: {file_name}", status='PROCESSING')
            elif len(clean_body) > 12000:
                # Legacy callers without a deterministic delta retain a bounded
                # cleanup fallback.
                MAX_BODY_CHARS = 12000
                log_worker_event(audit_log, f"Email body is massive ({len(clean_body)} chars). Chunking...", status='PROCESSING')
                chunks = [clean_body[i:i + MAX_BODY_CHARS] for i in range(0, len(clean_body), MAX_BODY_CHARS)]
                unrolled_parts = []
                for idx, chunk in enumerate(chunks):
                    log_worker_event(audit_log, f"Unrolling chunk {idx+1}/{len(chunks)}...", status='PROCESSING')
                    chunk_res = ai_service.process_content(
                        content=chunk, 
                        skill_name="email_unroll", 
                        source_type="email",
                        metadata={
                            "chat_template_kwargs": {"enable_thinking": False},
                            "max_tokens": 768,
                            "request_timeout": 120,
                        }
                    )
                    unrolled_parts.append(chunk_res.get('response') or chunk_res.get('text') or "")
                raw_markdown = "\n\n--- THREAD CONTINUATION ---\n\n".join(unrolled_parts)
            else:
                log_worker_event(audit_log, f"Unrolling email thread history: {file_name}", status='PROCESSING')
                unroll_result = ai_service.process_content(
                    content=clean_body, 
                    skill_name="email_unroll", 
                    source_type="email",
                    metadata={
                        "chat_template_kwargs": {"enable_thinking": False},
                        "max_tokens": 768,
                        "request_timeout": 120,
                    }
                )
                raw_markdown = unroll_result.get('response') or unroll_result.get('text') or ""
            
            # DEBUG LOG
            if raw_markdown:
                log_worker_event(audit_log, f"Successfully unrolled thread history.", status='PROCESSING')
            
            extraction = {
                "normalized_text": raw_markdown,
                "text": raw_markdown,
                "mode": "text_direct",
                "transcription_status": "complete" if raw_markdown else "failed"
            }
        else:
            # LEGACY PATH: Binary files (PDF, Excel, etc.) go to docproc
            email = Email.objects.get(id=email_id)
            real_file_id = file_id # For attachments, the id is already correct
            att_content = graph.get_attachment_content(user_email, email.graph_id, real_file_id)
            content = None
            if 'contentBytes' in att_content:
                import base64
                content = base64.b64decode(att_content['contentBytes'])

            if not content:
                raise ValueError(f"Could not retrieve content for {file_name}")

            extraction = doc_processor.get_extraction_result(content, file_name, page_limit=None)
            raw_markdown = extraction.get("normalized_text") or extraction.get("text") or ""
        
        # 2. Build complete, bounded evidence for the structured extraction pass.
        # The full source remains in normalized_text and is independently chunked
        # for retrieval. Only the model-facing evidence is reduced and cached.
        from ai_orchestrator.services.chat_document_chunks import ChatDocumentChunkService
        log_worker_event(audit_log, f"Extracting bounded evidence: {file_name}", status='PROCESSING')
        analysis_context, _ = ChatDocumentChunkService(
            progress=lambda message: log_worker_event(audit_log, f"{file_name}: {message}", status='PROCESSING'),
            cache_scope=f"email-analysis:{email.email_account_id}:{file_id}",
        ).build_context(
            [{"id": str(file_id), "name": file_name, "text": raw_markdown}],
            (
                "Extract all investment evidence from this source. Preserve exact numbers, units, company and contact "
                "names, dates, risks, open questions, conflicts, and source references across every section."
            ),
        )
        evidence_result = ai_service.process_content(
            content=analysis_context,
            skill_name="document_evidence_extraction",
            source_type="document_evidence",
            source_id=str(file_id),
            metadata={
                "document_name": file_name,
                "chat_template_kwargs": {"enable_thinking": False},
                "max_tokens": 4096,
                "request_timeout": 180,
                "enforce_context_budget": True,
            },
        )
        normalized_json = (
            evidence_result.get("parsed_json", evidence_result)
            if isinstance(evidence_result, dict)
            else {}
        )
        
        # 3. Persist as DealDocument & DocumentChunk
        # We repurpose _persist_folder_analysis_document but pass normalized data
        analysis_doc = _persist_folder_analysis_document(
            audit_log_id=audit_log_id,
            file_info={**file_info, "deal_id": deal_id},
            extraction={**extraction, "normalized_json": normalized_json},
            ai_service=ai_service,
            embed_service=embed_service,
        )
        
        return {
            **_analysis_document_to_result(analysis_doc),
            "normalized_json": normalized_json,
            "analysis_context": analysis_context,
        }
    except Exception as e:
        logger.error(f"Thread document processing failed for {file_name}: {e}")
        return {"status": "failed", "file_name": file_name, "error": str(e)}


@shared_task(bind=True)
def finalize_thread_analysis_async(self, results, deal_id: str | None, audit_log_id: str):
    """
    Chord callback for autonomous email thread analysis.
    Synthesizes the finalized deal state from all parallel document extractions.
    """
    from ai_orchestrator.models import AIAuditLog
    from ai_orchestrator.services.ai_processor import AIProcessorService
    from ai_orchestrator.services.chat_document_chunks import ChatDocumentChunkService
    from ai_orchestrator.prompt_contracts import TITLE_EVIDENCE_SCHEMA
    from deals.models import Deal, DealAnalysis
    from deals.services.deal_creation import DealCreationService
    from deals.services.deal_field_synthesis import DealFieldSynthesisService

    audit_log = AIAuditLog.objects.get(id=audit_log_id)
    deal = Deal.objects.filter(id=deal_id).first() if deal_id else None
    prior_analysis_id = (audit_log.source_metadata or {}).get("deal_analysis_id")
    if deal and prior_analysis_id and DealAnalysis.objects.filter(id=prior_analysis_id, deal=deal).exists():
        return {
            "status": "success",
            "deal_id": str(deal.id),
            "deal_analysis_id": str(prior_analysis_id),
            "idempotent_replay": True,
        }
    ai_service = AIProcessorService()
    
    passed_results = [r for r in results if r.get("status") == "passed"]
    
    if not passed_results:
        log_worker_event(audit_log, "No documents successfully processed in thread.", status='FAILED', done=True)
        return {"error": "No documents processed"}

    log_worker_event(audit_log, f"Synthesizing thread intelligence from {len(passed_results)} documents...", status='PROCESSING')
    
    # Gather all normalized data for the final prompt
    intelligence_context = []
    for r in passed_results:
        artifact = dict(r.get("document_artifact") or r.get("normalized_json") or {})
        # Full source text is retained in the persisted analysis document and
        # retrieval chunks. The cached analysis context already covers every
        # section without duplicating that unbounded text in final synthesis.
        artifact.pop("normalized_text", None)
        intelligence_context.append({
            "name": r.get("file_name"),
            "evidence": r.get("analysis_context") or r.get("normalized_text"),
            "intel": artifact,
        })

    # Add proposed intelligence if available
    proposed_intel = (audit_log.source_metadata or {}).get("proposed_intel", {})
    if proposed_intel:
        intelligence_context.insert(0, {
            "name": "ROUTING_PROPOSAL",
            "intel": proposed_intel
        })

    full_context_json = json.dumps(intelligence_context, default=str)
    if len(full_context_json.encode('utf-8')) > ChatDocumentChunkService.FINAL_BYTES:
        log_worker_event(
            audit_log,
            f"Context is too large ({len(full_context_json)} chars). Reducing all email evidence...",
            status='PROCESSING',
        )
        final_content, _ = ChatDocumentChunkService(
            progress=lambda message: log_worker_event(audit_log, message, status='PROCESSING'),
            cache_scope=f"email-synthesis:{audit_log_id}",
        ).build_context(
            [{"id": audit_log_id, "name": "Email thread evidence", "text": full_context_json}],
            (
                "Prepare complete evidence for final deal synthesis. Preserve every source name, exact metric, unit, "
                "date, company and contact identity, risk, conflict, diligence gap, and open question."
            ),
        )
    else:
        final_content = full_context_json

    # DEBUG: Log the exact JSON payload being sent for final synthesis
    log_worker_event(audit_log, f"Starting final synthesis pass. Context Payload (First 3000 chars):\n{final_content[:3000]}", status='PROCESSING')

    # 3. FINAL FUSION
    # We now fetch the dynamic schema from the skill if possible, or use a default
    DEAL_SCHEMA = {
        "type": "object",
        "properties": {
            "deal_model_data": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "industry": {"type": "string"},
                    "sector": {"type": "string"},
                    "funding_ask": {"type": "string"},
                    "funding_ask_for": {"type": "string"},
                    "priority": {"type": "string", "enum": ["High", "Medium", "Low"]},
                    "city": {"type": "string"},
                    "state": {"type": "string"},
                    "country": {"type": "string"},
                    "themes": {"type": "array", "items": {"type": "string"}},
                    "is_female_led": {"type": "boolean"},
                    "deal_summary": {"type": "string"},
                    "deal_details": {"type": "string"},
                    "company_details": {"type": "string"},
                    "priority_rationale": {"type": "string"}
                },
                "required": [
                    "title", "industry", "sector", "funding_ask", "funding_ask_for", 
                    "priority", "city", "state", "country", "themes", 
                    "is_female_led", "deal_summary", "deal_details", "company_details", "priority_rationale"
                ],
                "additionalProperties": False
            },
            "source_relationships": {
                "type": "object",
                "properties": {
                    "bank": {
                        "type": "object",
                        "properties": {
                            "name": {"type": ["string", "null"]},
                            "website_domain": {"type": ["string", "null"]},
                            "description": {"type": ["string", "null"]}
                        },
                        "required": ["name", "website_domain", "description"],
                        "additionalProperties": False
                    },
                    "primary_contact": {
                        "type": ["object", "null"],
                        "properties": {
                            "name": {"type": ["string", "null"]},
                            "email": {"type": ["string", "null"]},
                            "designation": {"type": ["string", "null"]},
                            "linkedin_url": {"type": ["string", "null"]}
                        },
                        "required": ["name", "email", "designation", "linkedin_url"],
                        "additionalProperties": False
                    },
                    "additional_contacts": {"type": "array", "items": {"type": "object"}},
                    "relationship_metadata": {
                        "type": "object",
                        "properties": {
                            "source_type": {"type": ["string", "null"]},
                            "source_documents": {"type": "array", "items": {"type": "string"}},
                            "confidence": {"type": ["string", "null"], "enum": ["High", "Medium", "Low", None]},
                            "ambiguities": {"type": "array", "items": {"type": "string"}}
                        },
                        "required": ["source_type", "source_documents", "confidence", "ambiguities"],
                        "additionalProperties": False
                    }
                },
                "required": ["bank", "primary_contact", "additional_contacts", "relationship_metadata"],
                "additionalProperties": False
            },
            "analyst_report": {"type": "string"},
            "metadata": {
                "type": "object",
                "properties": {
                    "ambiguous_points": {"type": "array", "items": {"type": "string"}},
                    "documents_analyzed": {"type": "array", "items": {"type": "string"}},
                    "cross_document_conflicts": {"type": "array", "items": {"type": "object"}},
                    "missing_information_requests": {"type": "array", "items": {"type": "string"}},
                    "title_evidence": TITLE_EVIDENCE_SCHEMA,
                },
                "required": [
                    "ambiguous_points", "documents_analyzed", "cross_document_conflicts",
                    "missing_information_requests", "title_evidence",
                ],
                "additionalProperties": False
            }
        },
        "required": ["deal_model_data", "source_relationships", "analyst_report", "metadata"],
        "additionalProperties": False
    }

    result = ai_service.process_content(
        content=final_content,
        skill_name="email_thread_synthesis",
        source_type="email",
        metadata={
            "deal_title": deal.title if deal else proposed_intel.get("company_name"),
            "deal_summary": deal.deal_summary if deal else "",
            # The parent email workflow must remain PROCESSING while the
            # optional per-section completion pass runs.
            "temperature": 0.0,
            "max_tokens": int(getattr(settings, "EMAIL_SYNTHESIS_MAX_TOKENS", 16384)),
            "enforce_context_budget": True,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {
                "type": "json_schema", 
                "json_schema": {
                    "name": "email_deal_synth", 
                    "schema": DEAL_SCHEMA, 
                    "strict": True
                }
            }
        }
    )

    analysis = result
    
    if analysis and "error" not in analysis:
        # Some constrained local models return a valid evidence-rich context
        # but omit the optional analyst_report field. Never persist a blank
        # visible report when the synthesis response contains usable prose.
        if not str(analysis.get("analyst_report") or "").strip():
            fallback_report = next(
                (
                    str(analysis.get(key) or "").strip()
                    for key in ("_full_context", "response", "_raw_response")
                    if str(analysis.get(key) or "").strip()
                ),
                "",
            )
            if fallback_report:
                analysis = dict(analysis)
                analysis["analyst_report"] = fallback_report

        # Ensure deal_model_data has title if deal is missing
        if not analysis.get("deal_model_data", {}).get("title"):
            analysis.setdefault("deal_model_data", {})["title"] = proposed_intel.get("company_name")

        # A valid JSON envelope is not proof that the report itself is complete.
        # Preserve a stable prefix, then generate and cache the missing tail one
        # section at a time so a short model response cannot silently omit IC sections.
        try:
            from ai_orchestrator.services.report_sections import ICReportSectionService
            from ai_orchestrator.services.report_section_evidence import ICReportSectionEvidenceService

            analysis = dict(analysis)
            # The legacy email synthesis prompt embeds source names directly
            # in the context, which produces repeated ``[FW: ...]`` strings in
            # the report. Reuse the same ranked retrieval/citation contract as
            # the durable VDR report path whenever captured email documents are
            # available. This gives the section generator verified R-markers,
            # page/sheet/cell locators, and one deduplicated references block.
            email_section_evidence = None
            if deal:
                email_docs = list(
                    DealDocument.objects.filter(
                        deal=deal,
                        transcription_status=TranscriptionStatus.COMPLETE,
                    ).order_by("created_at", "id")
                )
                if email_docs:
                    email_section_evidence = ICReportSectionEvidenceService(
                        deal=deal,
                        documents=email_docs,
                    )

            def retrieve_email_section(title):
                if email_section_evidence is None:
                    return {"context": final_content, "metadata": {"strategy": "legacy_context"}, "citations": None}
                try:
                    return email_section_evidence.retrieve(title)
                except Exception as exc:
                    log_worker_event(
                        audit_log,
                        f"Section retrieval fallback for {title}: {exc}",
                        status="PROCESSING",
                    )
                    return {"context": final_content, "metadata": {"strategy": "legacy_context_fallback"}, "citations": None}

            analysis["analyst_report"] = ICReportSectionService.complete(
                ai_service=ai_service,
                report=analysis.get("analyst_report") or "",
                evidence=final_content,
                analysis=analysis,
                source_id=str(audit_log.source_id or audit_log_id),
                progress=lambda message: log_worker_event(audit_log, message, status="PROCESSING"),
                evidence_for_section=retrieve_email_section,
                # The first email fusion pass can return a complete-looking
                # report with legacy ``[FW: ...]`` source text. Force the
                # section pass when ranked document evidence is available so
                # every section is rebuilt with verified R-marker citations.
                force_regenerate=bool(email_section_evidence),
            )
        except Exception as exc:
            error_msg = f"Incomplete IC report: {exc}"
            audit_log.status = "FAILED"
            audit_log.is_success = False
            audit_log.error_message = error_msg
            audit_log.save(update_fields=["status", "is_success", "error_message"])
            log_worker_event(audit_log, error_msg, status="FAILED", done=True)
            return {"error": error_msg}

        # Apply the synthesis to the actual Deal object if it exists
        latest_existing_analysis = (
            deal.analyses.order_by("-version", "-created_at").first()
            if deal
            else None
        )
        latest_existing_payload = (
            latest_existing_analysis.analysis_json
            if latest_existing_analysis and isinstance(latest_existing_analysis.analysis_json, dict)
            else {}
        )
        existing_canonical_snapshot = latest_existing_payload.get("canonical_snapshot") or {}
        analysis_kind = AnalysisKind.SUPPLEMENTAL if deal else AnalysisKind.INITIAL
        document_evidence = [
            item.get("normalized_json") or item.get("document_artifact") or {}
            for item in passed_results
            if item.get("normalized_json") or item.get("document_artifact")
        ]
        normalized_analysis = _normalize_synthesis_result(
            analysis,
            previous_snapshot=existing_canonical_snapshot,
            analysis_kind=analysis_kind,
            document_evidence=document_evidence,
            analysis_input_files=[{"file_name": r["file_name"]} for r in passed_results],
            failed_files=[r for r in results if r.get("status") != "passed"],
        )
        normalized_analysis.setdefault("metadata", {})["audit_log_id"] = audit_log_id
        
        if deal:
            with transaction.atomic():
                deal = Deal.objects.select_for_update().get(id=deal.id)
                latest_analysis = deal.analyses.order_by("-version", "-created_at").first()
                next_version = latest_analysis.version + 1 if latest_analysis else 1
                deal_analysis = DealAnalysis.objects.create(
                    deal=deal,
                    version=next_version,
                    analysis_kind=AnalysisKind.SUPPLEMENTAL,
                    thinking=result.get("thinking", "") if isinstance(result, dict) else "",
                    ambiguities=normalized_analysis.get("metadata", {}).get("ambiguous_points", []),
                    analysis_json=normalized_analysis,
                )
                DealCreationService.apply_analysis_to_deal(
                    deal,
                    normalized_analysis,
                    overwrite=False,
                    overwrite_themes=False,
                )
                replacement_title = DealFieldSynthesisService.validated_title_replacement(
                    deal,
                    normalized_analysis.get("deal_model_data") or {},
                    normalized_analysis.get("metadata") or {},
                    {
                        str(item.get("file_name") or "").strip()
                        for item in passed_results
                        if str(item.get("file_name") or "").strip()
                    },
                )
                if replacement_title:
                    DealFieldSynthesisService.apply_title_replacement(
                        deal,
                        replacement_title,
                        source_id=f"email-synthesis:{deal_analysis.id}",
                    )

                for item in passed_results:
                    source_file_id = str(item.get("file_id") or "")
                    if not source_file_id or source_file_id.startswith("body_"):
                        continue
                    artifact = item.get("normalized_json") or item.get("document_artifact") or {}
                    DealDocument.objects.update_or_create(
                        deal=deal,
                        onedrive_id=source_file_id,
                        defaults={
                            "title": item.get("file_name") or "Email attachment",
                            "document_type": item.get("document_type") or artifact.get("document_type") or DocumentType.OTHER,
                            "extracted_text": item.get("extracted_text") or item.get("normalized_text") or "",
                            "normalized_text": item.get("normalized_text") or "",
                            "evidence_json": artifact,
                            "source_map_json": artifact.get("source_map", {}) if isinstance(artifact, dict) else {},
                            "table_json": artifact.get("tables_summary", []) if isinstance(artifact, dict) else [],
                            "key_metrics_json": artifact.get("metrics", []) if isinstance(artifact, dict) else [],
                            "reasoning": item.get("document_reasoning") or "",
                            "extraction_manifest": item.get("extraction_manifest") or {},
                            "is_ai_analyzed": True,
                            "transcription_status": TranscriptionStatus.COMPLETE,
                        },
                    )
                source_meta = audit_log.source_metadata or {}
                source_meta["deal_analysis_id"] = str(deal_analysis.id)
                source_meta["deal_analysis_version"] = next_version
                audit_log.source_metadata = source_meta
        
        audit_log.parsed_json = normalized_analysis
        audit_log.status = 'COMPLETED'
        audit_log.is_success = True
        
        # Prepare file tree for later VDR confirm
        source_meta = audit_log.source_metadata or {}
        source_meta["passed_files"] = passed_results
        source_meta["failed_files"] = [r for r in results if r.get("status") != "passed"]
        source_meta["interaction_status"] = "pending"
        source_meta["interaction_mode"] = "editable"
        audit_log.source_metadata = source_meta
        
        audit_log.save(update_fields=['parsed_json', 'status', 'is_success', 'source_metadata'])
        log_worker_event(audit_log, "Deal intelligence synthesized successfully.", status='COMPLETED', done=True)
        
        return {
            "status": "success",
            "deal_id": str(deal.id) if deal else None,
            "deal_analysis_id": str(deal_analysis.id) if deal else None,
        }
    else:
        error_msg = analysis.get("error", "AI model returned an empty or unparseable response.")
        log_worker_event(audit_log, f"Synthesis failed: {error_msg}", status='FAILED', done=True)
        return {"error": f"Synthesis failed: {error_msg}"}


def _competitor_result_key(item: dict) -> str:
    if not isinstance(item, dict):
        return "name:"
    cin = str((item or {}).get("cin") or "").strip().upper()
    if cin:
        return f"cin:{cin}"
    ticker = str((item or {}).get("ticker") or "").strip().upper()
    exchange = str((item or {}).get("exchange") or "").strip().upper()
    if ticker:
        return f"ticker:{exchange}:{ticker}"
    name = str((item or {}).get("name") or (item or {}).get("company_name") or "").strip().casefold()
    return f"name:{name}"


def _format_competitor_items_report(competitors: list[dict], *, title: str) -> str:
    if not competitors:
        return f"# {title}\n\nNo new competitors were found for the requested search."

    lines = [f"# {title}", ""]
    for index, competitor in enumerate(competitors, start=1):
        name = competitor.get("name") or competitor.get("company_name") or "Unknown company"
        notes = competitor.get("notes") or competitor.get("nature_of_competition") or competitor.get("core_business") or ""
        region = competitor.get("country_or_region") or competitor.get("region") or competitor.get("country") or ""
        company_type = competitor.get("company_type") or "unknown"
        ticker = competitor.get("ticker") or ""
        exchange = competitor.get("exchange") or ""
        lines.append(f"## {index}. {name}")
        lines.append(f"- Company Type: {company_type}")
        if ticker or exchange:
            lines.append(f"- Public Market ID: {exchange or 'N/A'} / {ticker or 'N/A'}")
        if region:
            lines.append(f"- Region: {region}")
        if notes:
            lines.append(f"- Notes: {notes}")
        evidence_urls = competitor.get("evidence_urls") or []
        if evidence_urls:
            lines.append("- Sources:")
            for url in evidence_urls[:3]:
                lines.append(f"  - {url}")
        lines.append("")
    return "\n".join(lines).strip()


def _extract_json_object_from_text(text: str) -> dict:
    if not text:
        return {}
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {}
    try:
        parsed = json.loads(text[start:end + 1])
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _company_news_list(value) -> list:
    if isinstance(value, list):
        return [item for item in value if item]
    return []


def _company_news_item_text(item) -> str:
    if isinstance(item, str):
        return item.strip()
    if not isinstance(item, dict):
        return str(item).strip()

    title = item.get("title") or item.get("headline") or item.get("name") or item.get("topic") or "Finding"
    summary = item.get("summary") or item.get("detail") or item.get("description") or item.get("rationale") or ""
    date = item.get("date") or item.get("published_at") or ""
    source = item.get("source") or item.get("publisher") or ""
    url = item.get("url") or item.get("link") or item.get("source_url") or ""

    parts = [str(title).strip()]
    if date:
        parts.append(f"Date: {date}")
    if summary:
        parts.append(str(summary).strip())
    if source or url:
        parts.append(f"Source: {' - '.join(str(part).strip() for part in [source, url] if part)}")
    return " | ".join(part for part in parts if part)


def _format_company_news_markdown(research: dict, *, company_name: str, generated_at) -> str:
    generated_label = generated_at.strftime("%Y-%m-%d %H:%M %Z") if hasattr(generated_at, "strftime") else str(generated_at)
    lines = [
        f"# Public Domain News Research - {company_name}",
        "",
        f"Generated: {generated_label}",
        "",
    ]

    executive_summary = research.get("executive_summary") or research.get("summary") or ""
    if executive_summary:
        lines.extend(["## Executive Summary", "", str(executive_summary).strip(), ""])

    news_cards = _company_news_list(research.get("news_cards"))
    if news_cards:
        lines.extend(["## News Cards", ""])
        for item in news_cards:
            text = _company_news_item_text(item)
            if text:
                lines.append(f"- {text}")
                if isinstance(item, dict) and item.get("evidence_quote"):
                    lines.append(f"  Supporting search excerpt: {item['evidence_quote']}")
        lines.append("")

    category_labels = [
        ("funding", "Funding / Fundraise"),
        ("litigation", "Litigation / Regulatory"),
        ("patents", "Patents / IP"),
        ("founders", "Founder / Promoter"),
        ("awards", "Awards / Recognition"),
        ("red_flags", "Red Flags"),
        ("green_flags", "Green Flags"),
        ("other", "Other Material News"),
    ]
    for key, label in category_labels:
        items = _company_news_list(research.get(key))
        if not items:
            continue
        lines.extend([f"## {label}", ""])
        for item in items:
            text = _company_news_item_text(item)
            if text:
                lines.append(f"- {text}")
        lines.append("")

    sources = _company_news_list(research.get("sources"))
    if sources:
        lines.extend(["## Sources", ""])
        for source in sources:
            if isinstance(source, dict):
                title = source.get("title") or source.get("publisher") or source.get("url") or "Source"
                url = source.get("url") or source.get("link") or ""
                date = source.get("date") or source.get("published_at") or ""
                source_line = str(title)
                if date:
                    source_line += f" ({date})"
                if url:
                    source_line += f" - {url}"
                lines.append(f"- {source_line}")
            else:
                lines.append(f"- {source}")
        lines.append("")

    return "\n".join(lines).strip()


def _company_news_preview_items(research: dict) -> list[str]:
    preview = []
    for item in _company_news_list(research.get("news_cards")):
        text = _company_news_item_text(item)
        if text:
            preview.append(text)
        if len(preview) >= 5:
            return preview
    for key in ("red_flags", "green_flags", "funding", "litigation", "other"):
        for item in _company_news_list(research.get(key)):
            text = _company_news_item_text(item)
            if text:
                preview.append(text)
            if len(preview) >= 5:
                return preview
    return preview


def _company_news_cards(research: dict) -> list[dict]:
    cards = []
    for item in _company_news_list(research.get("news_cards")):
        if isinstance(item, dict):
            title = item.get("title") or item.get("headline")
            summary = item.get("summary") or item.get("detail") or item.get("description")
            if title or summary:
                cards.append({
                    "title": title or "Public-domain finding",
                    "summary": summary or "",
                    "category": item.get("category") or "news",
                    "sentiment": item.get("sentiment") or item.get("flag") or "neutral",
                    "date": item.get("date") or item.get("published_at") or "",
                    "source": item.get("source") or item.get("publisher") or "",
                    "url": item.get("url") or item.get("link") or item.get("source_url") or "",
                })

    if cards:
        return cards[:5]

    category_map = [
        ("red_flags", "red_flag", "red"),
        ("litigation", "litigation", "red"),
        ("green_flags", "green_flag", "green"),
        ("awards", "award", "green"),
        ("funding", "funding", "neutral"),
        ("patents", "ip", "neutral"),
        ("founders", "founder", "neutral"),
        ("other", "news", "neutral"),
    ]
    for key, category, sentiment in category_map:
        for item in _company_news_list(research.get(key)):
            if isinstance(item, dict):
                title = item.get("title") or item.get("headline") or "Public-domain finding"
                summary = item.get("summary") or item.get("detail") or item.get("description") or ""
                source = item.get("source") or item.get("publisher") or ""
                url = item.get("url") or item.get("link") or item.get("source_url") or ""
                date = item.get("date") or item.get("published_at") or ""
            else:
                title = str(item)[:120]
                summary = str(item)
                source = ""
                url = ""
                date = ""
            cards.append({
                "title": title,
                "summary": summary,
                "category": category,
                "sentiment": sentiment,
                "date": date,
                "source": source,
                "url": url,
            })
            if len(cards) >= 5:
                return cards
    return cards


def _ground_company_news_cards(research: dict, search_results: list[dict]) -> list[dict]:
    from .services.company_news import ground_cards
    return ground_cards(research, search_results)


@shared_task(queue='high_priority')
def fetch_company_news_async_task(deal_id: str, instruction: str = "", existing_news: list[dict] | None = None) -> dict:
    """
    Runs SearXNG-grounded VM research for public-domain company/promoter news,
    persists each run as a dated memo document, and vectorizes it for retrieval.
    """
    active_log = None
    try:
        deal = Deal.objects.get(id=deal_id)
        generated_at = timezone.now()
        instruction = str(instruction or "").strip()
        existing_news = existing_news or []

        from .services.company_news import (
            NEWS_CONTRACT, CATEGORIES, news_queries, select_evidence, merge_cards, publication_date,
        )
        # Previous findings must come from this deal's saved memo, not client JSON.
        previous_cards = []
        if instruction or existing_news:
            previous = DealDocument.objects.filter(
                deal=deal, title__startswith="Public Domain News Research",
            ).order_by("-created_at").first()
            if previous:
                previous_cards = (previous.source_map_json or {}).get("news_cards") or []
        existing_news = previous_cards
        search_directive = (
            "Review the supplied company-anchored web search evidence for recent material "
            "developments and historical litigation, regulatory and promoter risks. "
            "Avoid duplicate events; distinguish publication dates from event dates. "
            f"Analyst focus, treated as a research topic: {instruction or 'Balanced company news and material risks'}."
        )

        existing_names = [
            str(item.get("title") or "").strip()
            for item in existing_news
            if isinstance(item, dict) and str(item.get("title") or "").strip()
        ][:30]

        from ai_orchestrator.services.pipeline_registry import PipelineRegistryService
        _, prompt, _ = PipelineRegistryService.render_prompt_stage(
            "public_news_research",
            "research",
            search_directive=search_directive,
            deal_title=deal.title,
            sector=deal.sector or "N/A",
            industry=deal.industry or "N/A",
            location=f"{deal.city or 'N/A'}, {deal.country or 'N/A'}",
            existing_findings=", ".join(existing_names) if existing_names else "None",
        )
        system_prompt, _, system_stage = PipelineRegistryService.render_prompt_stage(
            "public_news_research", "system"
        )
        if not system_prompt:
            system_prompt = system_stage.prompt_revision.user_template

        from ai_orchestrator.services.search_provider import SearXNGProviderService
        recent_queries, background_queries = news_queries(
            deal.title, industry=deal.industry or deal.sector or "",
            country=deal.country or "", instruction=instruction,
        )
        search_query = " | ".join(recent_queries + background_queries)
        search_service = SearXNGProviderService()
        active_log = AIRuntimeService.start_pipeline_stage(
            "public_news_research",
            "web_search",
            source_type="company_news_research",
            source_id=str(deal.id),
            context_label=f"Company news: {deal.title}: Web search",
            source_metadata={"deal_id": str(deal.id), "query": search_query},
            celery_task_id=getattr(getattr(current_task, "request", None), "id", None),
        )
        search_service.set_audit_context(
            source_type="company_news_research",
            source_id=str(deal.id),
            context_label=f"Company news: {deal.title}",
            parent_audit_log_id=str(active_log.id) if active_log else None,
            celery_task_id=getattr(getattr(current_task, "request", None), "id", None),
        )
        search_context_data = {
            "purpose": "company news", "company": deal.title,
            "industry": deal.industry or deal.sector or "",
            "geography": deal.country or "", "question": instruction or "company news and material risks",
        }
        recent_results = search_service.search_many(
            recent_queries, results_per_query=10, max_results=24,
            context=search_context_data, time_range="year",
        )
        recent_status = search_service.last_status
        if recent_status == "planning_failed":
            raise RuntimeError("The search planner is unavailable. No company news search ran.")
        recent_plan = getattr(search_service, "last_plan", {})
        background_results = search_service.search_many(
            background_queries, results_per_query=8, max_results=12,
            context={**search_context_data, "purpose": "historical company litigation and promoter risks; no date restriction"},
        )
        background_status = search_service.last_status
        if not recent_results and not background_results and (
            recent_status in {"failed", "partial"} or background_status in {"planning_failed", "failed", "partial"}
        ):
            raise RuntimeError("The company news search could not complete. No news memo was generated.")
        background_plan = getattr(search_service, "last_plan", {})
        company_results = select_evidence(recent_results + background_results, deal.title, generated_at.date())
        undated_count = sum(not item.get("published_date") for item in company_results)
        search_results = [dict(item, retrieved_at=generated_at.isoformat())
                          for item in company_results if item.get("published_date")]
        AIRuntimeService.finish_pipeline_stage(
            active_log,
            result={"query": search_query, "sources": len(search_results)},
        )
        active_log = None
        search_context = search_service.format_context(search_results)
        search_context += "\nPublication metadata, empty means unknown:\n" + json.dumps([
            {"url": item["url"], "published_date": item.get("published_date", "")}
            for item in search_results
        ])
        system_prompt += "\n" + NEWS_CONTRACT

        augmented_prompt = f"Using ONLY the following web search context:\n{search_context}\n\n{prompt}"

        from ai_orchestrator.services.llm_providers import VLLMProviderService
        service = VLLMProviderService()
        active_log = AIRuntimeService.start_pipeline_stage(
            "public_news_research",
            "synthesis",
            source_type="company_news_research",
            source_id=str(deal.id),
            context_label=f"Company news: {deal.title}: News synthesis",
            source_metadata={"deal_id": str(deal.id), "source_count": len(search_results)},
            celery_task_id=getattr(getattr(current_task, "request", None), "id", None),
        )
        result = service.execute_standard({
            "model": AIRuntimeService.get_text_model(),
            "system": system_prompt,
            "prompt": augmented_prompt,
            "options": {
                "max_tokens": 4000,
                "temperature": 0.0,
            },
        }, timeout=None)

        response_text = result.get("response") or ""
        research = _extract_json_object_from_text(response_text)
        if not research:
            research = {
                "overview": response_text[:700],
                "executive_summary": response_text[:1800],
                "news_cards": [],
                "funding": [],
                "litigation": [],
                "patents": [],
                "founders": [],
                "awards": [],
                "red_flags": [],
                "green_flags": [],
                "other": [],
                "sources": [],
            }
        AIRuntimeService.finish_pipeline_stage(
            active_log,
            result={"response_chars": len(response_text), "parsed_json": bool(research)},
        )
        active_log = None

        if not research.get("executive_summary") and research.get("overview"):
            research["executive_summary"] = research.get("overview")
        active_log = AIRuntimeService.start_pipeline_stage(
            "public_news_research",
            "ground_cards",
            source_type="company_news_research",
            source_id=str(deal.id),
            context_label=f"Company news: {deal.title}: Ground news cards",
            source_metadata={"deal_id": str(deal.id), "source_count": len(search_results)},
            celery_task_id=getattr(getattr(current_task, "request", None), "id", None),
        )
        news_cards = _ground_company_news_cards(research, search_results)
        warnings = []
        if undated_count:
            warnings.append(f"Withheld {undated_count} company-matched sources without a verifiable publication date.")
        if not search_results:
            warnings.append("No company-matched search evidence was returned. This does not establish the absence of news or risks.")
        if recent_status in {"failed", "planning_failed"} or background_status in {"failed", "planning_failed"}:
            warnings.append("Part of the search failed or could not be planned; coverage is incomplete.")
        if not news_cards:
            warnings.append("No grounded company news cards passed the source URL and evidence-quote checks.")
        # Reuse only previously validated cards saved by this pipeline; new findings win.
        validated_previous = [card for card in previous_cards if isinstance(card, dict)
                              and card.get("evidence_level") == "search_snippet" and card.get("evidence_quote")
                              and card.get("date_source") == "search_result_publication_metadata"
                              and publication_date(card.get("date"))]
        news_cards = merge_cards(news_cards, validated_previous)
        # Build all persisted summaries and category claims from accepted cards.
        summary = "\n".join(f"{card['title']}: {card['summary']} ({card['url']})" for card in news_cards)
        research = {
            "overview": summary or "No source-supported company news was established by this search.",
            "executive_summary": summary or "No source-supported company news was established by this search.",
            "sources": list(dict.fromkeys(card["url"] for card in news_cards)),
            **{key: [card for card in news_cards if card.get("category") == key] for key in CATEGORIES},
        }
        research["news_cards"] = news_cards
        AIRuntimeService.finish_pipeline_stage(
            active_log,
            result={"grounded_cards": len(news_cards), "sources": len(search_results)},
        )
        active_log = None

        news_risks = (
            _company_news_list(research.get("litigation"))
            + _company_news_list(research.get("red_flags"))
            + [
                card for card in news_cards
                if str(card.get("sentiment") or "").lower() == "red"
            ]
        )
        ledger_insights = {
            "industry_context": str(
                research.get("overview") or research.get("executive_summary") or ""
            ).strip(),
            "funding_rationale": [
                text for text in (
                    _company_news_item_text(item)
                    for item in _company_news_list(research.get("funding"))
                ) if text
            ],
            "risks": [
                text for text in (_company_news_item_text(item) for item in news_risks)
                if text
            ],
        }

        markdown_report = _format_company_news_markdown(
            research,
            company_name=deal.title or "Company",
            generated_at=generated_at,
        )
        source_map = {
            "source": "searxng_vm_web_research",
            "search_provider": "searxng",
            "inference_provider": "vllm",
            "generated_at": generated_at.isoformat(),
            "evidence_level": "search_snippet",
            "search_coverage": {
                "recent_plan": recent_plan, "background_plan": background_plan,
                "recent_status": recent_status, "background_status": background_status,
                "raw_results": len(recent_results) + len(background_results),
                "selected_sources": len(search_results),
                "undated_sources_withheld": undated_count,
            },
            "overview": research.get("overview") or research.get("executive_summary") or "",
            "news_cards": news_cards,
            "warnings": warnings,
            "ledger_insights": ledger_insights,
        }
        title = f"Public Domain News Research - {generated_at.date().isoformat()}"

        active_log = AIRuntimeService.start_pipeline_stage(
            "public_news_research",
            "persist_memo",
            source_type="company_news_research",
            source_id=str(deal.id),
            context_label=f"Company news: {deal.title}: Persist research memo",
            source_metadata={"deal_id": str(deal.id), "grounded_cards": len(news_cards)},
            celery_task_id=getattr(getattr(current_task, "request", None), "id", None),
        )
        doc = DealDocument.objects.create(
            deal=deal,
            title=title,
            document_type=DocumentType.MEMO,
            extracted_text=markdown_report,
            normalized_text=markdown_report,
            evidence_json={},
            source_map_json=source_map,
            reasoning="Public-domain company news research grounded in SearXNG evidence and synthesized by the configured VM model.",
            is_indexed=False,
            is_ai_analyzed=False,
            transcription_status=TranscriptionStatus.COMPLETE,
            chunking_status=ChunkingStatus.NOT_CHUNKED,
            last_transcribed_at=generated_at,
        )

        artifact = {
            "document_name": title,
            "document_type": DocumentType.MEMO,
            "document_summary": research.get("executive_summary") or "",
            "claims": (
                _company_news_list(research.get("funding"))
                + _company_news_list(research.get("patents"))
                + _company_news_list(research.get("founders"))
                + _company_news_list(research.get("awards"))
                + _company_news_list(research.get("green_flags"))
                + _company_news_list(research.get("other"))
            ),
            "metrics": [],
            "tables_summary": [],
            "contacts_found": [],
            "risks": _company_news_list(research.get("litigation")) + _company_news_list(research.get("red_flags")),
            "open_questions": [],
            "citations": _company_news_list(research.get("sources")),
            "reasoning": "SearXNG-grounded VM research; verify material findings against primary sources during diligence.",
            "quality_flags": ["public_domain_news_research"],
            "normalized_text": markdown_report,
            "source_map": source_map,
        }
        DocumentArtifactService.persist_artifact(doc, artifact)
        AIRuntimeService.finish_pipeline_stage(
            active_log,
            result={"document_id": str(doc.id), "title": title},
        )
        active_log = None

        indexed = False
        active_log = AIRuntimeService.start_pipeline_stage(
            "public_news_research",
            "embed_memo",
            source_type="company_news_research",
            source_id=str(deal.id),
            context_label=f"Company news: {deal.title}: Embed research memo",
            source_metadata={"deal_id": str(deal.id), "document_id": str(doc.id)},
            celery_task_id=getattr(getattr(current_task, "request", None), "id", None),
        )
        try:
            indexed = EmbeddingService().vectorize_document(doc)
        except Exception as embedding_error:
            AIRuntimeService.finish_pipeline_stage(active_log, error=embedding_error)
            active_log = None
            logger.warning("Company news document vectorization failed for %s: %s", doc.id, embedding_error, exc_info=True)
        else:
            AIRuntimeService.finish_pipeline_stage(active_log, result={"indexed": bool(indexed)})
            active_log = None

        doc.refresh_from_db()
        return {
            "response": markdown_report,
            "research": research,
            "overview": research.get("overview") or research.get("executive_summary") or "",
            "news_cards": news_cards,
            "warnings": warnings,
            "preview_items": _company_news_preview_items(research),
            "counts": {
                "red_flags": len([card for card in news_cards if str(card.get("sentiment")).lower() == "red"]),
                "green_flags": len([card for card in news_cards if str(card.get("sentiment")).lower() == "green"]),
                "sources": len(_company_news_list(research.get("sources"))),
            },
            "document": {
                "id": str(doc.id),
                "title": doc.title,
                "created_at": doc.created_at.isoformat() if doc.created_at else None,
                "is_indexed": bool(doc.is_indexed),
                "chunking_status": doc.chunking_status,
            },
            "indexed": bool(indexed or doc.is_indexed),
            "generated_at": generated_at.isoformat(),
        }
    except Exception as e:
        AIRuntimeService.finish_pipeline_stage(active_log, error=e)
        logger.error("Company news web search failed for deal %s: %s", deal_id, str(e), exc_info=True)
        return {"error": str(e)}


@shared_task(queue='high_priority')
def fetch_competitors_async_task(deal_id: str, instruction: str = "", existing_competitors: list[dict] | None = None) -> dict:
    """
    Execute one public and one private aggregated SearXNG search, enrich evidence
    from selected pages, and extract grounded competitors with the local model.
    CIN/VI enrichment remains deferred until the user selects candidates.
    """
    import logging
    logger = logging.getLogger(__name__)
    persist_log = None
    try:
        from deals.models import Deal
        deal = Deal.objects.get(id=deal_id)
        instruction = str(instruction or "").strip()
        existing_competitors = list(deal.competitor_candidates or [])
        existing_keys = {
            _competitor_result_key(item)
            for item in existing_competitors
            if _competitor_result_key(item) not in {"name:", "cin:"}
        }
        from .services.competitor_web_research import CompetitorWebResearchService

        research = CompetitorWebResearchService().research(
            company_name=deal.title,
            sector=deal.sector or "",
            industry=deal.industry or "",
            location=", ".join(value for value in [deal.city, deal.country] if value),
            business_summary=deal.deal_summary or "",
            instruction=instruction,
            existing_competitors=existing_competitors,
            tracking_context={
                "source_id": str(deal.id),
                "context_label": f"Competitor research: {deal.title}",
                "celery_task_id": getattr(getattr(current_task, "request", None), "id", None),
                "deal_id": str(deal.id),
                "deal_title": deal.title,
            },
        )
        raw_competitors = research.get("competitors", [])
        competitors = []
        seen_keys = set(existing_keys)
        for competitor in raw_competitors:
            key = _competitor_result_key(competitor)
            if key in {"name:", "cin:"} or key in seen_keys:
                continue
            seen_keys.add(key)
            competitors.append(competitor)

        # Persist pipeline output in the worker so the ledger is updated even if
        # the browser closes before its polling loop receives the result.
        persist_log = AIRuntimeService.start_pipeline_stage(
            "competitor_research",
            "persist_candidates",
            source_type="competitor_research",
            source_id=str(deal.id),
            context_label=f"Competitor research: {deal.title}: Persist candidates",
            source_metadata={
                "deal_id": str(deal.id),
                "deal_title": deal.title,
                "candidate_count": len(competitors),
            },
            celery_task_id=getattr(getattr(current_task, "request", None), "id", None),
        )
        with transaction.atomic():
            locked_deal = Deal.objects.select_for_update().get(id=deal_id)
            previous_competitors = list(locked_deal.competitor_candidates or [])
            persisted_competitors = list(previous_competitors)
            persisted_keys = {
                _competitor_result_key(item)
                for item in persisted_competitors
                if _competitor_result_key(item) not in {"name:", "cin:"}
            }
            saved_at = timezone.now().isoformat()
            for competitor in competitors:
                key = _competitor_result_key(competitor)
                if key not in persisted_keys:
                    persisted_competitors.append({**competitor, "saved_at": saved_at})
                    persisted_keys.add(key)
            locked_deal.competitor_candidates = persisted_competitors
            locked_deal.updated_at = timezone.now()
            locked_deal.save(update_fields=["competitor_candidates", "updated_at"])
            from deals.services.field_provenance import record_deal_field_changes
            record_deal_field_changes(
                locked_deal,
                {"competitor_candidates": (previous_competitors, persisted_competitors)},
                source_type="AI",
                source_id="pipeline:competitor_search",
            )
        AIRuntimeService.finish_pipeline_stage(
            persist_log,
            result={
                "new_candidates": len(competitors),
                "total_candidates": len(persisted_competitors),
                "public": sum(item.get("company_type") == "listed_public" for item in competitors),
                "private": sum(item.get("company_type") == "private" for item in competitors),
            },
        )

        report_title = "Additional Competitor Search" if instruction else "Competitor Search Results"
        report = _format_competitor_items_report(competitors, title=report_title)
        if not competitors:
            return {
                "message": research.get("message", "Live web search returned no grounded competitors."),
                "response": research.get("response", ""),
                "competitors": [],
                "diagnostics": research.get("diagnostics", {}),
            }
        return {
            "response": report or research.get("response", ""),
            "competitors": competitors,
            "diagnostics": research.get("diagnostics", {}),
        }
            
    except Exception as e:
        AIRuntimeService.finish_pipeline_stage(persist_log, error=e)
        logger.error(f"Async fetch competitors failed: {str(e)}")
        return {"error": str(e)}


@shared_task(queue='high_priority')
def enrich_competitors_vi_async_task(deal_id: str, competitors: list[dict], limit: int = 10) -> dict:
    """
    Enrich selected competitors in ordered phases:
    1. Resolve CINs for selected companies.
    2. Fetch and store VI profiles using those CINs.
    3. Embed the fetched VI profiles for local AI retrieval.
    """
    try:
        from deals.models import Deal, VentureIntelligenceCompanyProfile
        from deals.services.competitor_intelligence import enrich_competitors_for_deal
        from deals.services.screener import ScreenerCompanyService
        from deals.services.venture_intelligence import VentureIntelligenceService

        deal = Deal.objects.get(id=deal_id)
        vi_enrichment = enrich_competitors_for_deal(deal, competitors or [], limit=limit)
        embedding_result = {
            "status": "skipped",
            "vi_profiles_indexed": 0,
            "screener_profiles_indexed": 0,
            "vi_profile_errors": [],
        }

        vi_profile_errors = []
        vi_service = VentureIntelligenceService()
        screener_service = ScreenerCompanyService()
        embed_service = EmbeddingService()
        if not embed_service.is_embedding_available(timeout=5):
            embedding_result["status"] = "skipped_unavailable"
            embedding_result["reason"] = embed_service._last_embedding_error or "Embedding provider unavailable."
            vi_enrichment["steps"] = {
                **(vi_enrichment.get("steps") or {}),
                "embedding": embedding_result,
            }
            return {
                "status": "SUCCESS",
                "vi_enrichment": vi_enrichment,
                "enrichment": vi_enrichment,
            }

        for item in vi_enrichment.get("enriched", []):
            profile_id = item.get("profile_id")
            if not profile_id:
                continue
            try:
                profile = VentureIntelligenceCompanyProfile.objects.get(id=profile_id)
                if item.get("source_route") == "public_screener" or getattr(profile, "data_source", "") == "screener":
                    screener_service.index_profile_for_rag(profile, deal=deal)
                    embedding_result["screener_profiles_indexed"] += 1
                else:
                    vi_service.index_profile_for_rag(profile, deal=deal)
                    embedding_result["vi_profiles_indexed"] += 1
            except Exception as profile_embed_err:
                logger.warning("Competitor profile embedding failed for profile %s: %s", profile_id, profile_embed_err)
                vi_profile_errors.append({
                    "profile_id": profile_id,
                    "name": item.get("name", ""),
                    "error": str(profile_embed_err),
                })
        embedding_result["vi_profile_errors"] = vi_profile_errors
        embedding_result["status"] = "success" if not vi_profile_errors else "partial"

        vi_enrichment["steps"] = {
            **(vi_enrichment.get("steps") or {}),
            "embedding": embedding_result,
        }
        return {
            "status": "SUCCESS",
            "vi_enrichment": vi_enrichment,
            "enrichment": vi_enrichment,
        }
    except Exception as e:
        logger.error(f"Async competitor VI enrichment failed: {str(e)}")
        return {
            "status": "FAILURE",
            "error": str(e),
        }


@shared_task(queue='high_priority')
def enrich_deal_vi_async_task(
    deal_id: str,
    company_name: str | None = None,
    cin: str | None = None,
    relation_type: str = "target",
    raw_data: dict | None = None,
    audit_log_id: str | None = None,
) -> dict:
    """
    Enrich a deal target or competitor VI profile in the Celery worker.
    """
    from ai_orchestrator.models import AIAuditLog

    audit_log = AIAuditLog.objects.filter(id=audit_log_id).first() if audit_log_id else None
    try:
        if relation_type == "target":
            from deals.services.deal_field_synthesis import DealFieldSynthesisService

            current_deal = Deal.objects.only("title").get(id=deal_id)
            if not DealFieldSynthesisService._is_placeholder_title(current_deal.title, set()):
                company_name = current_deal.title

        from deals.services.venture_intelligence import (
            VentureIntelligenceFetchError,
            VentureIntelligenceService,
        )

        if audit_log:
            audit_log.status = "PROCESSING"
            audit_log.source_metadata = {
                **(audit_log.source_metadata or {}),
                "company_name": company_name,
            }
            audit_log.save(update_fields=["status", "source_metadata"])
            broadcast_audit_log_update(audit_log)

        profile = VentureIntelligenceService().enrich_deal(
            deal_id=deal_id,
            company_name=company_name,
            cin=cin,
            relation_type=relation_type,
            raw_data=raw_data,
        )
        if audit_log:
            audit_log.status = "COMPLETED"
            audit_log.is_success = True
            audit_log.completed_at = timezone.now()
            audit_log.error_message = ""
            audit_log.raw_response = (
                f"Linked {relation_type} Venture Intelligence profile "
                f"{profile.name or profile.cin} to the deal."
            )
            audit_log.parsed_json = {
                "status": "SUCCESS",
                "profile_id": str(profile.id),
                "deal_id": deal_id,
                "relation_type": relation_type,
            }
            audit_log.save(
                update_fields=[
                    "status", "is_success", "completed_at", "error_message",
                    "raw_response", "parsed_json",
                ]
            )
            broadcast_audit_log_update(audit_log, event_type="terminal", done=True)
        return {
            "status": "SUCCESS",
            "profile_id": str(profile.id),
            "audit_log_id": str(audit_log.id) if audit_log else None,
        }
    except VentureIntelligenceFetchError as e:
        logger.error(f"Async deal VI profile fetch failed after CIN resolution: {str(e)}")
        partial_profile = None
        if e.resolved_cin:
            try:
                partial_profile = VentureIntelligenceService().persist_resolved_cin(
                    deal_id=deal_id,
                    resolution=e.resolution,
                    relation_type=relation_type,
                    fetch_error=e,
                )
            except Exception as persist_error:
                logger.error("Could not persist resolved CIN %s: %s", e.resolved_cin, persist_error, exc_info=True)
        if audit_log:
            audit_log.status = "FAILED"
            audit_log.is_success = False
            audit_log.completed_at = timezone.now()
            audit_log.error_message = str(e)
            audit_log.source_metadata = {
                **(audit_log.source_metadata or {}),
                "resolved_cin": e.resolved_cin,
                "cin_resolution_status": "resolved_fetch_failed",
            }
            audit_log.parsed_json = {
                "status": "PARTIAL",
                "resolved_cin": e.resolved_cin,
                "profile_id": str(partial_profile.id) if partial_profile else None,
                "deal_id": deal_id,
                "relation_type": relation_type,
                "cin_errors": e.cin_errors,
            }
            audit_log.save(update_fields=[
                "status", "is_success", "completed_at", "error_message",
                "source_metadata", "parsed_json",
            ])
            broadcast_audit_log_update(audit_log, event_type="terminal", done=True)
        return {
            "status": "PARTIAL",
            "resolved_cin": e.resolved_cin,
            "profile_id": str(partial_profile.id) if partial_profile else None,
            "error": str(e),
            "audit_log_id": str(audit_log.id) if audit_log else None,
        }
    except Exception as e:
        logger.error(f"Async deal VI enrichment failed: {str(e)}")
        if audit_log:
            audit_log.status = "FAILED"
            audit_log.is_success = False
            audit_log.completed_at = timezone.now()
            audit_log.error_message = str(e)
            audit_log.save(update_fields=[
                "status", "is_success", "completed_at", "error_message",
            ])
            broadcast_audit_log_update(audit_log, event_type="terminal", done=True)
        return {
            "status": "FAILURE",
            "error": str(e),
            "audit_log_id": str(audit_log.id) if audit_log else None,
        }


@shared_task(queue="high_priority")
def fill_deal_financials_from_documents_task(
    deal_id: str,
    audit_log_id: str | None = None,
) -> dict:
    """Fill missing target profile and financial fields from indexed documents."""
    from ai_orchestrator.models import AIAuditLog
    from deals.services.internal_financial_profile import InternalFinancialProfileService

    audit_log = AIAuditLog.objects.filter(id=audit_log_id).first() if audit_log_id else None
    try:
        if audit_log:
            audit_log.status = "PROCESSING"
            audit_log.save(update_fields=["status"])
            broadcast_audit_log_update(audit_log)

        deal = Deal.objects.get(id=deal_id)
        summary = InternalFinancialProfileService().extract(
            deal=deal,
            parent_audit_log_id=str(audit_log.id) if audit_log else None,
        )
        if audit_log:
            audit_log.status = "COMPLETED"
            audit_log.is_success = True
            audit_log.raw_response = (
                f"Updated {summary.get('profile_fields_updated', summary['profile_fields_added'])} "
                f"profile fields and {summary.get('financial_metrics_updated', summary['financial_metrics_added'])} "
                "financial metrics from indexed documents."
            )
            audit_log.parsed_json = {"status": "SUCCESS", "deal_id": deal_id, **summary}
            audit_log.save(
                update_fields=["status", "is_success", "raw_response", "parsed_json"]
            )
            broadcast_audit_log_update(audit_log, event_type="terminal", done=True)
        return {
            "status": "SUCCESS",
            "audit_log_id": str(audit_log.id) if audit_log else None,
            **summary,
        }
    except Exception as exc:
        logger.error("Internal-document financial fill failed: %s", exc, exc_info=True)
        if audit_log:
            audit_log.status = "FAILED"
            audit_log.is_success = False
            audit_log.error_message = str(exc)
            audit_log.save(update_fields=["status", "is_success", "error_message"])
            broadcast_audit_log_update(audit_log, event_type="terminal", done=True)
        return {
            "status": "FAILURE",
            "error": str(exc),
            "audit_log_id": str(audit_log.id) if audit_log else None,
        }


@shared_task(
    bind=True,
    max_retries=2,
    acks_late=True,
    reject_on_worker_lost=True,
    queue="high_priority",
)
def redo_deal_synthesis_task(self, deal_id: str, audit_log_id: str) -> dict:
    """Redo ledger and financial synthesis without reprocessing source documents."""
    from ai_orchestrator.models import AIAuditLog
    from deals.services.deal_synthesis import DealSynthesisService

    audit = AIAuditLog.objects.get(id=audit_log_id)
    metadata = dict(audit.source_metadata or {})
    if audit.status == "COMPLETED":
        return {
            "status": "SUCCESS",
            "audit_log_id": str(audit.id),
            "idempotent_replay": True,
            **(audit.parsed_json or {}),
        }

    try:
        audit.status = "PROCESSING"
        audit.error_message = ""
        audit.source_metadata = {
            **metadata,
            "queue_state": "processing",
            "workflow_stage": "deal_fields",
        }
        audit.save(update_fields=["status", "error_message", "source_metadata"])
        broadcast_audit_log_update(audit, event_type="snapshot", done=False)

        deal = Deal.objects.get(id=deal_id)
        synthesis = DealSynthesisService.run(
            deal,
            batch_key=f"manual-deal-synthesis:{audit.id}",
            source_type="manual_vdr",
            required_document_ids=list(metadata.get("required_document_ids") or []),
            parent_audit_log_id=str(audit.id),
        )
        analysis = synthesis["analysis"]
        financial = synthesis["financial"]
        warning = financial.get("warning")
        audit.status = "COMPLETED"
        audit.is_success = True
        audit.completed_at = timezone.now()
        audit.error_message = ""
        audit.raw_response = (
            f"Created deal analysis version {analysis.version}. "
            f"Financial synthesis status: {financial['status']}."
        )
        audit.parsed_json = {
            "status": "SUCCESS",
            "deal_id": deal_id,
            "analysis_id": str(analysis.id),
            "analysis_version": analysis.version,
            "financial": financial,
        }
        audit.source_metadata = {
            **metadata,
            "queue_state": "completed",
            "workflow_stage": "completed_with_warning" if warning else "completed",
            "field_synthesis_status": "completed",
            "field_synthesis_analysis_id": str(analysis.id),
            "financial_synthesis_status": financial["status"],
            "financial_synthesis_summary": financial.get("summary") or {},
            "financial_synthesis_warning": warning,
        }
        audit.save(update_fields=[
            "status", "is_success", "completed_at", "error_message", "raw_response",
            "parsed_json", "source_metadata",
        ])
        broadcast_audit_log_update(audit, event_type="terminal", done=True)
        return {"status": "SUCCESS", **audit.parsed_json}
    except Exception as exc:
        if self.request.retries < self.max_retries:
            audit.status = "PROCESSING"
            audit.is_success = False
            audit.error_message = f"Deal synthesis retry pending: {exc}"
            audit.source_metadata = {
                **metadata,
                "queue_state": "retrying",
                "workflow_stage": "retrying",
            }
            audit.save(update_fields=["status", "is_success", "error_message", "source_metadata"])
            broadcast_audit_log_update(audit, event_type="snapshot", done=False)
            raise self.retry(exc=exc, countdown=15 * (self.request.retries + 1))

        audit.status = "FAILED"
        audit.is_success = False
        audit.completed_at = timezone.now()
        audit.error_message = str(exc)
        audit.source_metadata = {
            **metadata,
            "queue_state": "failed",
            "workflow_stage": "failed",
        }
        audit.save(update_fields=[
            "status", "is_success", "completed_at", "error_message", "source_metadata",
        ])
        broadcast_audit_log_update(audit, event_type="terminal", done=True)
        raise


@shared_task(queue="high_priority")
def discover_sector_reports_task(deal_id: str, run_id: str | None = None) -> dict:
    """Discover public research metadata for a deal without attaching files."""
    from ai_orchestrator.models import AIAuditLog
    from .models import SectorResearchDiscoveryRun
    from .services.research_discovery import ResearchDiscoveryService

    run = None
    audit_log = None
    try:
        if run_id:
            run = SectorResearchDiscoveryRun.objects.select_related("deal").get(
                id=run_id,
                deal_id=deal_id,
            )
            if run.status not in {
                SectorResearchDiscoveryRun.Status.QUEUED,
                SectorResearchDiscoveryRun.Status.RUNNING,
            }:
                return {
                    "status": run.status,
                    "run_id": str(run.id),
                    "result_count": run.recommendations.count(),
                }
            run.status = SectorResearchDiscoveryRun.Status.RUNNING
            run.started_at = run.started_at or timezone.now()
            run.error = ""
            run.save(
                update_fields=["status", "started_at", "error", "updated_at"]
            )
            audit_log = AIAuditLog.objects.filter(id=run.audit_log_id).first()
            if audit_log:
                audit_log.status = "PROCESSING"
                audit_log.save(update_fields=["status"])
                broadcast_audit_log_update(audit_log)

        deal = Deal.objects.prefetch_related("vi_relations__company_profile").get(
            id=deal_id
        )
        target_relation = next(
            (
                relation
                for relation in deal.vi_relations.all()
                if relation.relation_type == "target"
            ),
            None,
        )
        cin = (
            str(target_relation.company_profile.cin or "").strip()
            if target_relation
            else ""
        )
        service = ResearchDiscoveryService()
        payload = service.discover(deal=deal, cin=cin)
        if run:
            persisted = service.persist_recommendations(
                deal=deal,
                run=run,
                payload=payload,
            )
            run.status = payload["status"]
            run.error = payload.get("error", "")
            run.queries = payload.get("queries", [])
            run.completed_at = timezone.now()
            run.save(
                update_fields=[
                    "status", "error", "queries", "completed_at", "updated_at",
                ]
            )
            payload["run_id"] = str(run.id)
            payload["persisted_count"] = len(persisted)
            if audit_log:
                audit_log.status = "COMPLETED"
                audit_log.is_success = True
                audit_log.completed_at = timezone.now()
                audit_log.raw_response = (
                    f"Discovered and ranked {len(persisted)} public research sources."
                )
                audit_log.parsed_json = {
                    "status": run.status,
                    "run_id": str(run.id),
                    "result_count": len(persisted),
                    "queries": payload.get("queries", []),
                }
                audit_log.source_metadata = {
                    **(audit_log.source_metadata or {}),
                    "result_count": len(persisted),
                    "document_types": sorted(
                        {item.document_type for item in persisted}
                    ),
                }
                audit_log.save(
                    update_fields=[
                        "status", "is_success", "raw_response", "parsed_json",
                        "source_metadata", "completed_at",
                    ]
                )
                broadcast_audit_log_update(
                    audit_log,
                    event_type="terminal",
                    done=True,
                )
        return payload
    except Deal.DoesNotExist:
        payload = {
            "status": "FAILED",
            "error": "Deal not found.",
            "recommendations": [],
        }
    except SectorResearchDiscoveryRun.DoesNotExist:
        payload = {
            "status": "FAILED",
            "error": "Research discovery run not found.",
            "recommendations": [],
        }
    except Exception as exc:
        logger.exception("Sector research discovery failed for deal %s", deal_id)
        payload = {
            "status": "FAILED",
            "error": str(exc),
            "recommendations": [],
        }
    if run:
        run.status = SectorResearchDiscoveryRun.Status.FAILED
        run.error = payload["error"]
        run.completed_at = timezone.now()
        run.save(
            update_fields=["status", "error", "completed_at", "updated_at"]
        )
    if audit_log:
        audit_log.status = "FAILED"
        audit_log.is_success = False
        audit_log.completed_at = timezone.now()
        audit_log.error_message = payload["error"]
        audit_log.save(
            update_fields=[
                "status", "is_success", "error_message", "completed_at",
            ]
        )
        broadcast_audit_log_update(audit_log, event_type="terminal", done=True)
    return payload


@shared_task(queue="high_priority")
def acquire_sector_research_task(acquisition_id: str) -> dict:
    from ai_orchestrator.services.realtime import broadcast_audit_log_update
    from .models import SectorResearchAcquisition
    from .services.research_acquisition import ResearchAcquisitionService

    with transaction.atomic():
        acquisition = SectorResearchAcquisition.objects.select_for_update().select_related(
            "deal", "recommendation", "audit_log"
        ).get(id=acquisition_id)
        if acquisition.status != SectorResearchAcquisition.Status.QUEUED:
            return {"status": acquisition.status, "acquisition_id": acquisition_id}
        acquisition.status = SectorResearchAcquisition.Status.DOWNLOADING
        acquisition.started_at = acquisition.started_at or timezone.now()
        acquisition.save(update_fields=["status", "started_at", "updated_at"])
    audit = acquisition.audit_log
    try:
        if audit:
            audit.status = "PROCESSING"
            audit.save(update_fields=["status"])
            broadcast_audit_log_update(audit)
        document = ResearchAcquisitionService().execute(acquisition)
        acquisition.refresh_from_db()
        if audit:
            audit.status = "COMPLETED"
            audit.is_success = acquisition.status == SectorResearchAcquisition.Status.COMPLETED
            audit.parsed_json = {
                "acquisition_id": str(acquisition.id),
                "status": acquisition.status,
                "document_id": str(document.id),
                "source_url": acquisition.source_url,
                "final_url": acquisition.final_url,
                "checksum_sha256": acquisition.checksum_sha256,
                "citations": acquisition.citations,
            }
            audit.error_message = acquisition.error_detail
            audit.save(update_fields=["status", "is_success", "parsed_json", "error_message"])
            broadcast_audit_log_update(audit, event_type="terminal", done=True)
        return {"status": acquisition.status, "acquisition_id": str(acquisition.id), "document_id": str(document.id)}
    except Exception as error:
        acquisition.refresh_from_db()
        if audit:
            audit.status = "FAILED"
            audit.is_success = False
            audit.error_message = str(error)
            audit.parsed_json = {
                "acquisition_id": str(acquisition.id),
                "status": acquisition.status,
                "error_code": acquisition.error_code,
                "error_detail": acquisition.error_detail,
            }
            audit.save(update_fields=["status", "is_success", "error_message", "parsed_json"])
            broadcast_audit_log_update(audit, event_type="terminal", done=True)
        raise
