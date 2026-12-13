import logging
import os
import re
import uuid
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from functools import reduce
from operator import and_, or_
from urllib.parse import urlsplit

import django_filters.rest_framework as django_filters
import requests
from django.conf import settings
from django.contrib.postgres.search import TrigramSimilarity
from rest_framework import viewsets, filters, status
from rest_framework.decorators import action
from rest_framework.pagination import PageNumberPagination
from rest_framework.response import Response
from rest_framework.permissions import IsAuthenticated
from django_filters.rest_framework import DjangoFilterBackend
from django.db import transaction
from django.core.cache import cache
from django.core.exceptions import ValidationError as DjangoValidationError
from django.db.models import CharField, Count, DateTimeField, Exists, F, IntegerField, JSONField, OuterRef, Prefetch, Q, Subquery, Value
from django.db.models.functions import Cast, Coalesce, Greatest, Trim
from django.db.models.fields.json import KeyTextTransform
from django.utils import timezone
from django.utils.dateparse import parse_date, parse_datetime
from drf_spectacular.utils import extend_schema, extend_schema_view
from core.mixins import ErrorHandlingMixin
from .models import (
    Deal, DealAnalysis, DealContradiction, DealDocument,
    DealStatus,
    DealPassReasonRemediationAudit,
    DealReceiptDateAudit, DealReceiptDateSuggestion,
    FundClassificationSourceType, FundClassificationState,
    SectorResearchAcquisition, SectorResearchDiscoveryRun,
    SectorResearchRecommendation, SectorResearchSourceRule,
    VentureIntelligenceCompanyRelation,
)
from .serializers import (
    DealSerializer, DealListSerializer, DealDetailSerializer,
    DealContradictionSerializer, DealDocumentSerializer,
    DealHeavyFieldsSerializer, SectorResearchAcquisitionSerializer, SectorResearchDiscoveryRunSerializer,
    SectorResearchRecommendationSerializer, SectorResearchSourceRuleSerializer,
)
from .services.deal_creation import DealCreationService
from .services.document_artifacts import DocumentArtifactService
from ai_orchestrator.services.document_processor import DocumentProcessorService
from .services.folder_analysis import FolderAnalysisService
from .services.receipt_date_evidence import ReceiptDateEvidenceService
from .services.report_status import is_complete_analyst_report
from ai_orchestrator.models import AIAuditLog, DocumentChunk
from ai_orchestrator.services.runtime import AIRuntimeService

logger = logging.getLogger(__name__)

COMPETITOR_RESEARCH_LOCK_SECONDS = 45 * 60
COMPANY_NEWS_RESEARCH_LOCK_SECONDS = 15 * 60


def _folder_scan_batch_payload(audit):
    if not audit:
        return {
            "batch_id": None,
            "status": "idle",
            "queue_state": "idle",
            "queued_count": 0,
            "completed_count": 0,
            "failed_count": 0,
            "skipped_count": 0,
            "files_found": 0,
            "readable_files_found": 0,
            "progress_percent": 0,
            "started_at": None,
            "completed_at": None,
            "failures": [],
        }
    metadata = audit.source_metadata or {}
    total = int(metadata.get("queued_count") or 0)
    completed = int(metadata.get("completed_count") or 0)
    failed = int(metadata.get("failed_count") or 0)
    skipped = int(metadata.get("skipped_count") or 0)
    processed = completed + failed + skipped
    return {
        "batch_id": str(audit.id),
        "status": str(audit.status or "PENDING").lower(),
        "queue_state": metadata.get("queue_state") or "queued",
        "queued_count": total,
        "completed_count": completed,
        "failed_count": failed,
        "skipped_count": skipped,
        "files_found": int(metadata.get("files_found") or 0),
        "readable_files_found": int(metadata.get("readable_files_found") or 0),
        "progress_percent": round((processed / total) * 100) if total else (100 if audit.completed_at else 0),
        "current_deal": metadata.get("current_deal"),
        "started_at": metadata.get("started_at") or audit.created_at.isoformat(),
        "completed_at": audit.completed_at.isoformat() if audit.completed_at else None,
        "failures": metadata.get("failures") or [],
    }


def _competitor_research_cache_key(deal_id):
    return f"deal:{deal_id}:competitor-research-task"


def _company_news_research_cache_key(deal_id):
    return f"deal:{deal_id}:company-news-research-task"


class SectorResearchSourceRuleViewSet(viewsets.ModelViewSet):
    serializer_class = SectorResearchSourceRuleSerializer
    queryset = SectorResearchSourceRule.objects.all()
    permission_classes = [IsAuthenticated]
    pagination_class = None

    def _is_admin(self):
        profile = getattr(self.request.user, "profile", None)
        return bool(self.request.user.is_staff or getattr(profile, "is_admin", False))

    def create(self, request, *args, **kwargs):
        if not self._is_admin():
            return Response({"detail": "Admin access is required."}, status=status.HTTP_403_FORBIDDEN)
        return super().create(request, *args, **kwargs)

    def update(self, request, *args, **kwargs):
        if not self._is_admin():
            return Response({"detail": "Admin access is required."}, status=status.HTTP_403_FORBIDDEN)
        return super().update(request, *args, **kwargs)

    def destroy(self, request, *args, **kwargs):
        if not self._is_admin():
            return Response({"detail": "Admin access is required."}, status=status.HTTP_403_FORBIDDEN)
        return super().destroy(request, *args, **kwargs)


class DealOrderingFilter(filters.OrderingFilter):
    """Keep undated deals after dated deals for either receipt-date direction."""

    def filter_queryset(self, request, queryset, view):
        ordering = self.get_ordering(request, queryset, view)
        if not ordering:
            return queryset

        expressions = []
        if request.query_params.get("search", "").strip():
            expressions.append(F('search_relevance').desc(nulls_last=True))
        for field in ordering:
            if field.lstrip('-') in {'received_at', 'last_analysis_at'}:
                expression = F(field.lstrip('-'))
                expressions.append(
                    expression.desc(nulls_last=True)
                    if field.startswith('-')
                    else expression.asc(nulls_last=True)
                )
            else:
                expressions.append(field)
        return queryset.order_by(*expressions)


class DealSearchFilter(filters.BaseFilterBackend):
    """Search deal identity fields with token-aware partial and fuzzy matching."""

    MIN_FUZZY_TERM_LENGTH = 3

    def filter_queryset(self, request, queryset, view):
        raw_query = request.query_params.get("search", "").strip()
        if not raw_query:
            return queryset

        terms = re.findall(r"[^\W_]+", raw_query, flags=re.UNICODE)
        if not terms:
            return queryset

        search_fields = getattr(view, "search_fields", ())
        term_queries = []
        term_scores = []

        for term in terms:
            field_queries = [
                Q(**{f"{field}__icontains": term})
                for field in search_fields
            ]
            field_scores = [
                TrigramSimilarity(field, term)
                for field in search_fields
            ]

            if len(term) >= self.MIN_FUZZY_TERM_LENGTH:
                field_queries.extend(
                    Q(**{f"{field}__trigram_similar": term})
                    for field in search_fields
                )

            term_queries.append(reduce(or_, field_queries, Q(pk__in=[])))
            term_scores.append(Coalesce(Greatest(*field_scores), 0.0))

        relevance = term_scores[0]
        for score in term_scores[1:]:
            relevance = relevance + score

        return (
            queryset
            .filter(reduce(and_, term_queries))
            .distinct()
            .annotate(search_relevance=relevance)
        )


def serialize_vi_cin_candidates(resolution):
    candidates = resolution.get("cin_candidates") or []
    if not isinstance(candidates, list):
        return []

    serialized = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        serialized.append({
            "cin": candidate.get("cin"),
            "entity_name": candidate.get("entity_name"),
            "confidence": candidate.get("confidence"),
            "source": candidate.get("source"),
            "rationale": candidate.get("rationale"),
            "used": candidate.get("cin") == resolution.get("cin"),
        })
    return serialized


class DealPagination(PageNumberPagination):
    page_size = 20
    page_size_query_param = 'page_size'
    max_page_size = 100


FUND_FILTER_ALIASES = {
    'FUND1': ['FUND1', 'Fund I', 'Fund 1'],
    'FUND2': ['FUND2', 'Fund II', 'Fund 2'],
    'FUND3': ['FUND3', 'Fund III', 'Fund 3'],
}


def filter_by_fund_alias(queryset, fund):
    aliases = FUND_FILTER_ALIASES.get(fund, [])
    if not aliases:
        return queryset.none()
    query = Q()
    for alias in aliases:
        query |= Q(fund__iexact=alias)
    return queryset.filter(query)


class DealFilterSet(django_filters.FilterSet):
    deal_status = django_filters.CharFilter(method='filter_deal_status')
    deal_group = django_filters.ChoiceFilter(
        choices=[
            ('active', 'In process'),
            ('passed', 'Passed'),
            ('portfolio', 'Portfolio'),
        ],
        method='filter_deal_group',
    )
    fund = django_filters.ChoiceFilter(
        choices=[
            ('FUND1', 'Fund I'),
            ('FUND2', 'Fund II'),
            ('FUND3', 'Fund III'),
        ],
        method='filter_fund',
    )
    sector = django_filters.CharFilter(lookup_expr='icontains')
    industry = django_filters.CharFilter(lookup_expr='icontains')
    city = django_filters.CharFilter(lookup_expr='icontains')
    bank_name = django_filters.CharFilter(field_name='bank__name', lookup_expr='icontains')
    banker_name = django_filters.CharFilter(field_name='primary_contact__name', lookup_expr='icontains')
    pass_reason = django_filters.CharFilter(field_name='reasons_for_passing', lookup_expr='icontains')
    pass_reason_state = django_filters.ChoiceFilter(
        choices=[('has_reason', 'Has reason'), ('missing', 'Missing reason')],
        method='filter_pass_reason_state',
    )
    fund_classification_state = django_filters.ChoiceFilter(
        choices=FundClassificationState.choices
    )
    has_analysis = django_filters.BooleanFilter(field_name='has_analysis')
    has_complete_analysis = django_filters.BooleanFilter(
        method='filter_has_complete_analysis'
    )
    has_vi_data = django_filters.BooleanFilter(field_name='has_vi_data')
    has_competitors = django_filters.BooleanFilter(
        method='filter_has_competitors'
    )
    folder_linked = django_filters.BooleanFilter(
        method='filter_folder_linked'
    )
    deal_document_count_min = django_filters.NumberFilter(
        field_name='deal_document_count',
        lookup_expr='gte',
    )
    deal_document_count_max = django_filters.NumberFilter(
        field_name='deal_document_count',
        lookup_expr='lte',
    )
    folder_document_count_min = django_filters.NumberFilter(
        field_name='folder_document_count',
        lookup_expr='gte',
    )
    folder_document_count_max = django_filters.NumberFilter(
        field_name='folder_document_count',
        lookup_expr='lte',
    )
    last_analysis_after = django_filters.DateFilter(
        field_name='last_analysis_at',
        lookup_expr='date__gte',
    )
    last_analysis_before = django_filters.DateFilter(
        field_name='last_analysis_at',
        lookup_expr='date__lte',
    )
    indexing_coverage = django_filters.ChoiceFilter(
        choices=[('complete', 'Complete'), ('partial', 'Partial'), ('none', 'None')],
        method='filter_indexing_coverage',
    )

    def filter_deal_group(self, queryset, name, value):
        if value == 'portfolio':
            return queryset.filter(deal_status='Portfolio')
        if value == 'passed':
            return queryset.filter(deal_status='Passed')
        if value == 'active':
            return queryset.filter(deal_status__in=['New', 'Interesting', 'Semi Interesting', 'To Pass'])
        return queryset

    def filter_deal_status(self, queryset, name, value):
        """Allow the ledger to request several statuses in one query."""
        requested = {status.strip() for status in str(value).split(',') if status.strip()}
        valid_statuses = {status.value for status in DealStatus}
        statuses = requested & valid_statuses
        return queryset.filter(deal_status__in=statuses) if statuses else queryset.none()

    def filter_fund(self, queryset, name, value):
        return filter_by_fund_alias(queryset, value)

    def filter_has_competitors(self, queryset, name, value):
        return queryset.filter(has_vi_competitors=value)

    def filter_has_complete_analysis(self, queryset, name, value):
        """Filter against the latest report's exact 11-section contract.

        The canonical report is stored in JSON and may live at either the
        top-level or canonical_snapshot key. The dashboard queryset already
        exposes the latest payload, so evaluate only when this opt-in filter
        is requested and then constrain the final SQL queryset by primary key.
        """
        complete_ids = [
            row['pk']
            for row in queryset.values('pk', 'latest_analysis_json')
            if is_complete_analyst_report(row.get('latest_analysis_json'))
        ]
        return queryset.filter(pk__in=complete_ids) if value else queryset.exclude(pk__in=complete_ids)

    def filter_folder_linked(self, queryset, name, value):
        linked = Q(source_onedrive_id__isnull=False) & ~Q(source_onedrive_id='')
        return queryset.filter(linked) if value else queryset.filter(~linked)

    def filter_pass_reason_state(self, queryset, name, value):
        normalized = Trim(Coalesce('reasons_for_passing', Value(''), output_field=CharField()))
        queryset = queryset.annotate(_pass_reason_filter=normalized)
        return queryset.exclude(_pass_reason_filter='') if value == 'has_reason' else queryset.filter(_pass_reason_filter='')

    def filter_indexing_coverage(self, queryset, name, value):
        if value == 'complete':
            return queryset.filter(
                coverage_document_count__gt=0,
                indexed_document_count__gte=F('coverage_document_count'),
            )
        if value == 'partial':
            return queryset.filter(
                indexed_document_count__gt=0,
                indexed_document_count__lt=F('coverage_document_count'),
            )
        if value == 'none':
            return queryset.filter(indexed_document_count=0)
        return queryset

    class Meta:
        model = Deal
        fields = [
            'bank', 'priority', 'deal_status', 'deal_group', 'fund', 'is_female_led',
            'management_meeting', 'business_proposal_stage', 'ic_stage',
            'sector', 'city', 'primary_contact',
            'industry',
            'bank_name', 'banker_name',
            'fund_classification_state',
            'has_analysis', 'has_complete_analysis', 'has_vi_data', 'has_competitors',
            'pass_reason', 'pass_reason_state', 'folder_linked',
            'deal_document_count_min', 'deal_document_count_max',
            'folder_document_count_min', 'folder_document_count_max',
            'last_analysis_after', 'last_analysis_before', 'indexing_coverage',
        ]


@extend_schema_view(
    list=extend_schema(
        summary="List all deal documents",
        description="Retrieve a list of all documents associated with deals.",
        tags=["Deal Documents"],
    ),
)
class DealDocumentViewSet(ErrorHandlingMixin, viewsets.ModelViewSet):
    queryset = DealDocument.objects.all()
    serializer_class = DealDocumentSerializer
    permission_classes = [IsAuthenticated]
    filter_backends = [DjangoFilterBackend, filters.SearchFilter, filters.OrderingFilter]
    search_fields = ['title', 'normalized_text', 'reasoning']
    filterset_fields = ['deal', 'document_type', 'is_indexed']
    ordering_fields = ['created_at', 'title', 'document_type']
    ordering = ['-created_at']

    @transaction.atomic
    def perform_create(self, serializer):
        if hasattr(self.request.user, 'profile'):
            serializer.save(uploaded_by=self.request.user.profile)
        else:
            serializer.save()

    @transaction.atomic
    def perform_destroy(self, instance):
        """Delete derived chunks while retaining source provenance as a visible gap."""
        from ai_orchestrator.models import DealRetrievalProfile
        from microsoft.models import EmailEvidenceLink

        document_id = str(instance.id)
        deal_id = instance.deal_id
        links = list(EmailEvidenceLink.objects.filter(document=instance))
        for link in links:
            link.occurrences.update(status='pending', error='')
        EmailEvidenceLink.objects.filter(id__in=[link.id for link in links]).update(
            index_status='pending',
            error='Deal document deleted from the VDR. Reprocess the source to restore it.',
        )
        DocumentChunk.objects.filter(source_type='document', source_id=document_id).delete()
        DealRetrievalProfile.objects.filter(deal_id=deal_id).delete()
        instance.delete()

    @action(detail=False, methods=['post'])
    def search(self, request):
        """
        Semantic search/RAG across all indexed documents.
        """
        query = request.data.get('query')
        deal_id = request.data.get('deal_id') # Optional filter
        
        if not query:
            return Response({"error": "query is required"}, status=400)
            
        try:
            from ai_orchestrator.services.ai_processor import AIProcessorService
            from ai_orchestrator.services.embedding_processor import EmbeddingService
            
            docs = DealDocument.objects.filter(is_indexed=True)
            if deal_id:
                docs = docs.filter(deal_id=deal_id)
                
            if not docs.exists():
                return Response({"response": "No indexed documents found to search through."}, status=200)

            embed_service = EmbeddingService()
            if deal_id:
                chunks = embed_service.search_similar_chunks(query, docs.first().deal, limit=10)
            else:
                chunks = embed_service.search_global_chunks(query, limit=10)
                allowed_ids = {str(doc.id) for doc in docs}
                chunks = [
                    chunk for chunk in chunks
                    if chunk.source_type != 'document' or chunk.source_id in allowed_ids
                ]

            doc_ids = {
                chunk.source_id for chunk in chunks
                if chunk.source_type == 'document' and chunk.source_id
            }
            matched_docs = {
                str(doc.id): doc
                for doc in docs.filter(id__in=doc_ids).select_related('deal')
            }

            evidence_blocks = []
            for doc in matched_docs.values():
                artifact = DocumentArtifactService.artifact_from_document(doc)
                evidence_blocks.append(
                    {
                        "deal_title": doc.deal.title,
                        "artifact_status": DocumentArtifactService.artifact_status(artifact),
                        "document_evidence": artifact,
                    }
                )

            chunk_blocks = []
            for chunk in chunks:
                title = (chunk.metadata or {}).get('title') or 'Source'
                chunk_blocks.append(
                    {
                        "source_id": chunk.source_id,
                        "source_type": chunk.source_type,
                        "title": title,
                        "chunk_kind": (chunk.metadata or {}).get("chunk_kind") or "text",
                        "citation_label": (chunk.metadata or {}).get("citation_label") or title,
                        "content": chunk.content[:1600],
                        "metadata": chunk.metadata or {},
                    }
                )

            context = (
                "[DOCUMENT EVIDENCE]\n"
                f"{evidence_blocks}\n\n"
                "[MATCHED CHUNKS]\n"
                f"{chunk_blocks}"
            )

            ai_service = AIProcessorService()
            from ai_orchestrator.services.pipeline_registry import PipelineRegistryService
            stage = PipelineRegistryService.resolve_stage(
                "analysis_support", "global_document_search"
            )
            
            result = ai_service.process_content(
                content="",
                skill_name=None,
                source_type="global_search",
                metadata={
                    "pipeline_key": stage.pipeline.key,
                    "stage_key": stage.stage.key,
                    "query": query,
                    "context": context,
                },
            )
            
            return Response({
                "query": query,
                "response": result.get('_raw_response', 'No answer generated.'),
                "thinking": result.get('thinking', '')
            })
        except Exception as e:
            return Response({"error": str(e)}, status=500)


@extend_schema_view(
    list=extend_schema(
        summary="List all deals",
        description="Retrieve a list of all deals with optional filtering and search.",
        tags=["Deals"],
    ),
    create=extend_schema(
        summary="Create a new deal",
        description="Create a new deal record.",
        tags=["Deals"],
    ),
    retrieve=extend_schema(
        summary="Retrieve a deal",
        description="Get detailed information about a specific deal.",
        tags=["Deals"],
    ),
    update=extend_schema(
        summary="Update a deal",
        description="Update all fields of a deal record.",
        tags=["Deals"],
    ),
    partial_update=extend_schema(
        summary="Partially update a deal",
        description="Update specific fields of a deal record.",
        tags=["Deals"],
    ),
    destroy=extend_schema(
        summary="Delete a deal",
        description="Delete a deal record.",
        tags=["Deals"],
    ),
)
class DealViewSet(ErrorHandlingMixin, viewsets.ModelViewSet):
    @action(detail=True, methods=['get'], url_path='citation-document')
    def citation_document(self, request, pk=None):
        """Resolve a citation label to an existing document, never a guessed URL."""
        import unicodedata
        deal = self.get_object()
        label = str(request.query_params.get('label') or '').strip()
        label = re.sub(r'^\[?Source:\s*', '', label, flags=re.I).rstrip(']')
        if not label or len(label) > 1500:
            return Response({'error':'A valid source label is required.'}, status=400)
        def normalized(value):
            return ' '.join(unicodedata.normalize('NFKC',str(value)).casefold().split())
        source = normalized(label)
        source_fields=('id','title','onedrive_id','file_url','deal__id','deal__title','deal__source_drive_id')
        documents = list(deal.documents.select_related('deal').only(*source_fields))
        if ': ' in label:
            owner = label.split(': ',1)[0]
            documents += list(DealDocument.objects.filter(deal__title__iexact=owner).select_related('deal').only(*source_fields))
        candidates = []
        for doc in documents:
            for title in (doc.title, f'{doc.deal.title}: {doc.title}'):
                name=normalized(title)
                if source == name or (source.startswith(name) and source[len(name):len(name)+1] in {',',';',']'}):
                    candidates.append(doc)
                    break
        candidates = list({doc.pk:doc for doc in candidates}.values())
        if len(candidates) != 1:
            return Response({'error':'The exact cited document could not be resolved. Open the source from the deal documents.'},status=404 if not candidates else 409)
        doc=candidates[0]
        metadata=DealDocument.objects.filter(pk=doc.pk).values_list('evidence_json__source_metadata',flat=True).first() or {}
        metadata=metadata if isinstance(metadata,dict) else {}
        attachment=doc.email_evidence_links.filter(active=True,kind='email_attachment').first()
        if request.query_params.get('download') == '1':
            if not attachment or not attachment.blob_id:
                return Response({'error':'Only captured email attachments can be downloaded here.'},status=404)
            from io import BytesIO
            from django.http import FileResponse
            try:
                content=attachment.blob.read_bytes()
            except (OSError,ValueError):
                return Response({'error':'The original email attachment is unavailable.'},status=404)
            response=FileResponse(BytesIO(content),as_attachment=True,filename=doc.title,
                content_type='application/octet-stream')
            response['Cache-Control']='private, no-store'
            return response
        open_url=None
        if not attachment:
            from ai_orchestrator.services.report_section_evidence import ICReportSectionEvidenceService
            open_url=ICReportSectionEvidenceService._safe_http_url(doc.file_url or metadata.get('source_url') or metadata.get('webUrl')) or None
            if not open_url:
                email_link=doc.email_evidence_links.filter(active=True,kind='email_link').first()
                if email_link:
                    open_url=ICReportSectionEvidenceService._safe_http_url((email_link.provenance or {}).get('source_url')) or None
        if not attachment and not open_url and doc.onedrive_id:
            from microsoft.services.graph_service import GraphAPIService, DMS_DRIVE_ID
            drive_id=metadata.get('source_drive_id') or doc.deal.source_drive_id or DMS_DRIVE_ID
            try:
                item=GraphAPIService().get_drive_item(drive_id,doc.onedrive_id)
                open_url=ICReportSectionEvidenceService._safe_http_url(item.get('webUrl')) or None
            except Exception:
                logger.warning('Could not obtain citation document web link %s',doc.pk)
        download_available=bool(attachment and attachment.blob_id)
        return Response({'document_id':str(doc.pk),'title':doc.title,'open_url':open_url,
            'download_available':download_available,
            'source_kind':'email_attachment' if attachment else 'document_link',
            'indexed_text':str(doc.normalized_text or doc.extracted_text or '') if not open_url and not download_available else ''})
    # Use select_related to avoid N+1 queries on foreign keys
    queryset = Deal.objects.select_related(
        'bank', 'primary_contact', 'request'
    ).prefetch_related(
        'responsibility', 'additional_contacts', 'field_provenance',
        Prefetch(
            'vi_relations',
            queryset=VentureIntelligenceCompanyRelation.objects.filter(
                relation_type='competitor',
            ).select_related('company_profile'),
            to_attr='selected_competitor_relations',
        ),
        Prefetch(
            'vi_relations',
            queryset=VentureIntelligenceCompanyRelation.objects.filter(relation_type='target')
            .select_related('company_profile').prefetch_related('company_profile__financial_statements'),
            to_attr='ledger_target_relations',
        ),
    ).annotate(
        latest_news_source_map=Subquery(
            DealDocument.objects.filter(
                deal_id=OuterRef('pk'),
                title__startswith='Public Domain News Research',
            ).order_by('-created_at').values('source_map_json')[:1],
            output_field=JSONField(),
        ),
        has_analysis=Exists(
            DealAnalysis.objects.filter(deal_id=OuterRef('pk'))
        ),
        latest_analysis_json=Subquery(
            DealAnalysis.objects.filter(deal_id=OuterRef('pk'))
            .order_by('-version', '-created_at')
            .values('analysis_json')[:1],
            output_field=JSONField(),
        ),
        latest_analysis_ambiguities=Subquery(
            DealAnalysis.objects.filter(deal_id=OuterRef('pk'))
            .order_by('-version', '-created_at')
            .values('ambiguities')[:1],
            output_field=JSONField(),
        ),
        last_analysis_at=Subquery(
            DealAnalysis.objects.filter(deal_id=OuterRef('pk'))
            .order_by('-version', '-created_at')
            .values('created_at')[:1],
            output_field=DateTimeField(),
        ),
        pending_task_count=Count(
            'tasks',
            filter=~Q(tasks__status='done'),
            distinct=True,
        ),
        pending_task_suggestion_count=Count(
            'task_suggestions',
            filter=Q(task_suggestions__state='pending'),
            distinct=True,
        ),
        has_vi_data=Exists(
            VentureIntelligenceCompanyRelation.objects.filter(
                deal_id=OuterRef('pk')
            )
        ),
        has_vi_competitors=Exists(
            VentureIntelligenceCompanyRelation.objects.filter(
                deal_id=OuterRef('pk'),
                relation_type='competitor',
            )
        ),
        has_receipt_date_suggestions=Exists(
            DealReceiptDateSuggestion.objects.filter(
                deal_id=OuterRef('pk'),
                status__in=['PENDING', 'CONFLICT'],
            )
        ),
        has_receipt_date_conflicts=Exists(
            DealReceiptDateSuggestion.objects.filter(
                deal_id=OuterRef('pk'),
                status='CONFLICT',
            )
        ),
        has_receipt_date_rejections=Exists(
            DealReceiptDateSuggestion.objects.filter(
                deal_id=OuterRef('pk'),
                status='REJECTED',
            )
        ),
        deal_document_count=Count(
            'documents',
            distinct=True,
        ),
        indexed_document_count=Count(
            'documents',
            filter=Q(documents__is_indexed=True),
            distinct=True,
        ),
        folder_document_count=Subquery(
            AIAuditLog.objects.filter(
                source_type='onedrive_folder',
                source_id=OuterRef('source_onedrive_id'),
            ).annotate(
                audit_drive_id=KeyTextTransform('drive_id', 'source_metadata'),
                audit_total_files=Cast(
                    KeyTextTransform('total_files', 'source_metadata'),
                    IntegerField(),
                ),
            ).filter(
                audit_drive_id=OuterRef('source_drive_id'),
                audit_total_files__isnull=False,
            ).order_by('-created_at').values('audit_total_files')[:1],
            output_field=IntegerField(),
        ),
    ).annotate(
        coverage_document_count=Coalesce('folder_document_count', 'deal_document_count'),
    )
    permission_classes = [IsAuthenticated]
    pagination_class = DealPagination
    filter_backends = [DjangoFilterBackend, DealSearchFilter, DealOrderingFilter]
    filterset_class = DealFilterSet
    search_fields = [
        'title', 'industry', 'sector', 'city', 'state',
        'country', 'bank__name', 'bank_name', 'legacy_investment_bank',
        'primary_contact__name', 'primary_contact_name',
    ]
    ordering_fields = [
        'received_at', 'created_at', 'title', 'priority', 'deal_status',
        'sector', 'industry', 'fund', 'city', 'funding_ask',
        'is_female_led', 'has_analysis', 'has_complete_analysis', 'has_vi_data', 'bank__name',
        'primary_contact__name', 'deal_document_count', 'folder_document_count',
        'indexed_document_count', 'last_analysis_at',
    ]
    ordering = ['-received_at', '-created_at']
    @staticmethod
    def _parse_funding_ask(value):
        if value in (None, ''):
            return 0.0

        cleaned_value = str(value).strip().replace(',', '')
        try:
            return float(Decimal(cleaned_value))
        except (InvalidOperation, ValueError, TypeError):
            return 0.0

    @staticmethod
    def _isoformat(value):
        return value.isoformat() if value else None

    @staticmethod
    def _truncate_text(value, limit=500):
        compact = " ".join((value or "").split())
        if len(compact) <= limit:
            return compact
        return f"{compact[:limit].rstrip()}..."

    @staticmethod
    def _chunk_kind(chunk):
        metadata = chunk.metadata if isinstance(chunk.metadata, dict) else {}
        return metadata.get("chunk_kind") or metadata.get("kind") or "text"

    @staticmethod
    def _chunk_source_title(chunk, documents_by_id):
        metadata = chunk.metadata if isinstance(chunk.metadata, dict) else {}
        if chunk.source_type == "document" and chunk.source_id:
            document = documents_by_id.get(str(chunk.source_id))
            if document:
                return document.title
        return (
            metadata.get("title")
            or metadata.get("filename")
            or metadata.get("document_name")
            or metadata.get("citation_label")
            or chunk.source_type.replace("_", " ").title()
        )

    def _serialize_chunk_inventory_item(self, chunk, documents_by_id):
        return {
            "id": str(chunk.id),
            "source_type": chunk.source_type,
            "source_id": chunk.source_id,
            "source_title": self._chunk_source_title(chunk, documents_by_id),
            "chunk_kind": self._chunk_kind(chunk),
            "content_preview": self._truncate_text(chunk.content, 700),
            "content_length": len(chunk.content or ""),
            "metadata": chunk.metadata or {},
            "embedding": {
                "is_embedded": chunk.embedding is not None,
                "model": chunk.embedding_model,
                "dimensions": chunk.embedding_dimensions,
                "indexed_at": self._isoformat(chunk.indexed_at),
            },
            "created_at": self._isoformat(chunk.created_at),
        }

    @action(detail=True, methods=['get'])
    def chunks(self, request, pk=None):
        """
        Paginated inventory of chunks and embeddings available to local deal chat.
        """
        deal = self.get_object()
        documents_by_id = {
            str(document.id): document
            for document in deal.documents.all()
        }

        queryset = DocumentChunk.objects.filter(deal=deal).order_by('-indexed_at', '-created_at')
        source_type = request.query_params.get("source_type")
        source_id = request.query_params.get("source_id")
        chunk_kind = request.query_params.get("chunk_kind")
        embedded = request.query_params.get("embedded")

        if source_type:
            queryset = queryset.filter(source_type=source_type)
        if source_id:
            queryset = queryset.filter(source_id=source_id)
        if chunk_kind:
            queryset = queryset.filter(metadata__chunk_kind=chunk_kind)
        if embedded in ("true", "1", "yes"):
            queryset = queryset.filter(embedding__isnull=False)
        elif embedded in ("false", "0", "no"):
            queryset = queryset.filter(embedding__isnull=True)

        paginator = DealPagination()
        page = paginator.paginate_queryset(queryset, request)
        items = [
            self._serialize_chunk_inventory_item(chunk, documents_by_id)
            for chunk in (page if page is not None else queryset)
        ]
        return paginator.get_paginated_response(items)

    @action(detail=True, methods=['get'])
    def knowledge_graph(self, request, pk=None):
        """
        Evidence map for the deal: documents, chunks, analyses, generated outputs,
        VI profiles, and saved relationship contexts.
        """
        deal = self.get_object()
        documents = list(deal.documents.all().order_by('-created_at'))
        documents_by_id = {str(document.id): document for document in documents}
        chunks = list(DocumentChunk.objects.filter(deal=deal).order_by('-indexed_at', '-created_at'))
        graph_chunk_node_limit = min(int(request.query_params.get("chunk_node_limit", 150)), 300)

        nodes = []
        edges = []
        node_ids = set()
        edge_ids = set()

        def add_node(node_id, node_type, label, status=None, metadata=None):
            if node_id in node_ids:
                return
            node_ids.add(node_id)
            nodes.append({
                "id": node_id,
                "type": node_type,
                "label": label,
                "status": status,
                "metadata": metadata or {},
            })

        def add_edge(source, target, relationship, metadata=None):
            if source not in node_ids or target not in node_ids:
                return
            edge_id = f"{source}->{target}:{relationship}"
            if edge_id in edge_ids:
                return
            edge_ids.add(edge_id)
            edges.append({
                "id": edge_id,
                "source": source,
                "target": target,
                "relationship": relationship,
                "metadata": metadata or {},
            })

        deal_node_id = f"deal:{deal.id}"
        add_node(deal_node_id, "deal", deal.title, deal.deal_status, {
            "priority": deal.priority,
            "deal_status": deal.deal_status,
            "sector": deal.sector,
            "industry": deal.industry,
            "fund": deal.fund,
        })

        for document in documents:
            artifact_status = None
            try:
                artifact_status = DocumentArtifactService.artifact_status(
                    DocumentArtifactService.artifact_from_document(document)
                )
            except Exception:
                artifact_status = None
            status_value = "indexed" if document.is_indexed else document.chunking_status or "not_indexed"
            document_node_id = f"document:{document.id}"
            add_node(document_node_id, "document", document.title, status_value, {
                "document_type": document.document_type,
                "is_indexed": document.is_indexed,
                "is_ai_analyzed": document.is_ai_analyzed,
                "initial_analysis_status": document.initial_analysis_status,
                "transcription_status": document.transcription_status,
                "chunking_status": document.chunking_status,
                "artifact_status": artifact_status,
                "onedrive_id": document.onedrive_id,
                "created_at": self._isoformat(document.created_at),
            })
            add_edge(deal_node_id, document_node_id, "has_document")

        chunks_by_source = defaultdict(list)
        for chunk in chunks:
            chunks_by_source[(chunk.source_type, chunk.source_id or "none")].append(chunk)

        chunk_node_ids_by_chunk_id = {}
        rendered_chunk_count = 0

        for (source_type, source_id), source_chunks in chunks_by_source.items():
            first_chunk = source_chunks[0]
            source_title = self._chunk_source_title(first_chunk, documents_by_id)
            embedded_count = sum(1 for chunk in source_chunks if chunk.embedding is not None)
            group_status = (
                "embedded" if embedded_count == len(source_chunks)
                else "partial" if embedded_count > 0
                else "not_embedded"
            )
            group_id = f"chunk_group:{source_type}:{source_id}"
            add_node(group_id, "chunk_group", source_title, group_status, {
                "source_type": source_type,
                "source_id": None if source_id == "none" else source_id,
                "chunk_count": len(source_chunks),
                "embedded_chunk_count": embedded_count,
                "chunk_kinds": sorted({self._chunk_kind(chunk) for chunk in source_chunks}),
            })

            parent_id = deal_node_id
            if source_type == "document" and str(source_id) in documents_by_id:
                parent_id = f"document:{source_id}"
            add_edge(parent_id, group_id, "has_chunks")

            for chunk in source_chunks:
                if rendered_chunk_count >= graph_chunk_node_limit:
                    continue
                chunk_id = f"chunk:{chunk.id}"
                chunk_node_ids_by_chunk_id[str(chunk.id)] = chunk_id
                rendered_chunk_count += 1
                add_node(chunk_id, "chunk", f"{self._chunk_kind(chunk).replace('_', ' ').title()} Chunk", "embedded" if chunk.embedding is not None else "not_embedded", {
                    "source_type": chunk.source_type,
                    "source_id": chunk.source_id,
                    "source_title": source_title,
                    "chunk_kind": self._chunk_kind(chunk),
                    "content_preview": self._truncate_text(chunk.content, 500),
                    "content_length": len(chunk.content or ""),
                    "embedding_model": chunk.embedding_model,
                    "embedding_dimensions": chunk.embedding_dimensions,
                    "indexed_at": self._isoformat(chunk.indexed_at),
                    "created_at": self._isoformat(chunk.created_at),
                })
                add_edge(group_id, chunk_id, "contains_chunk")

        analyses = list(deal.analyses.all().order_by('-version', '-created_at'))
        for analysis in analyses:
            analysis_node_id = f"analysis:{analysis.id}"
            analysis_json = analysis.analysis_json if isinstance(analysis.analysis_json, dict) else {}
            metadata = analysis_json.get("metadata") if isinstance(analysis_json.get("metadata"), dict) else {}
            add_node(analysis_node_id, "analysis", f"Analysis v{analysis.version}", analysis.analysis_kind, {
                "version": analysis.version,
                "analysis_kind": analysis.analysis_kind,
                "documents_analyzed": metadata.get("analysis_input_files") or [],
                "failed_files": metadata.get("failed_files") or [],
                "ambiguity_count": len(analysis.ambiguities or []),
                "created_at": self._isoformat(analysis.created_at),
            })
            add_edge(deal_node_id, analysis_node_id, "has_analysis")

        for generated_document in deal.generated_documents.all().order_by('-created_at'):
            generated_node_id = f"generated_document:{generated_document.id}"
            add_node(generated_node_id, "generated_document", generated_document.title, "ready" if generated_document.content else "queued", {
                "kind": generated_document.kind,
                "selected_deal_ids": generated_document.selected_deal_ids or [],
                "selected_document_ids": generated_document.selected_document_ids or [],
                "selected_chunk_ids": generated_document.selected_chunk_ids or [],
                "audit_log_id": generated_document.audit_log_id,
                "created_at": self._isoformat(generated_document.created_at),
            })
            add_edge(deal_node_id, generated_node_id, "generated")
            for document_id in generated_document.selected_document_ids or []:
                add_edge(generated_node_id, f"document:{document_id}", "used_document")
            for chunk_id in generated_document.selected_chunk_ids or []:
                add_edge(generated_node_id, chunk_node_ids_by_chunk_id.get(str(chunk_id), ""), "used_chunk")

        for relation in deal.vi_relations.select_related('company_profile').all():
            profile = relation.company_profile
            relation_type = relation.relation_type or "target"
            vi_node_id = f"vi:{profile.id}:{relation_type}"
            add_node(vi_node_id, "vi_competitor" if relation_type == "competitor" else "vi_target", profile.name or profile.registered_name, relation_type, {
                "profile_id": str(profile.id),
                "relation_type": relation_type,
                "registered_name": profile.registered_name,
                "cin": profile.cin,
                "sector": profile.sector,
                "industry": profile.industry,
                "website": profile.website,
                "total_funding": profile.total_funding,
                "city": profile.city,
                "created_at": self._isoformat(relation.created_at),
            })
            add_edge(deal_node_id, vi_node_id, "has_vi_profile")

        for context in deal.relationship_contexts.select_related('related_deal').all():
            context_node_id = f"relationship_context:{context.id}"
            label = context.related_deal.title if context.related_deal else context.relationship_type.replace("_", " ").title()
            add_node(context_node_id, "relationship_context", label, context.relationship_type, {
                "related_deal_id": str(context.related_deal_id) if context.related_deal_id else None,
                "notes": self._truncate_text(context.notes, 300),
                "selected_deal_ids": context.selected_deal_ids or [],
                "selected_document_ids": context.selected_document_ids or [],
                "selected_chunk_ids": context.selected_chunk_ids or [],
                "created_at": self._isoformat(context.created_at),
            })
            add_edge(deal_node_id, context_node_id, "has_relationship_context")
            for document_id in context.selected_document_ids or []:
                add_edge(context_node_id, f"document:{document_id}", "references_document")
            for chunk_id in context.selected_chunk_ids or []:
                add_edge(context_node_id, chunk_node_ids_by_chunk_id.get(str(chunk_id), ""), "references_chunk")

        embedded_chunk_count = sum(1 for chunk in chunks if chunk.embedding is not None)
        last_indexed_at = next((chunk.indexed_at for chunk in chunks if chunk.indexed_at), None)
        return Response({
            "summary": {
                "deal_id": str(deal.id),
                "document_count": len(documents),
                "indexed_document_count": sum(1 for document in documents if document.is_indexed),
                "chunk_count": len(chunks),
                "embedded_chunk_count": embedded_chunk_count,
                "vi_target_count": deal.vi_relations.filter(relation_type="target").count(),
                "vi_competitor_count": deal.vi_relations.filter(relation_type="competitor").count(),
                "analysis_count": len(analyses),
                "generated_document_count": deal.generated_documents.count(),
                "relationship_context_count": deal.relationship_contexts.count(),
                "last_indexed_at": self._isoformat(last_indexed_at),
                "graph_chunk_node_limit": graph_chunk_node_limit,
                "omitted_chunk_nodes": max(0, len(chunks) - rendered_chunk_count),
            },
            "nodes": nodes,
            "edges": edges,
        })

    @action(detail=False, methods=['get'])
    def dashboard_metrics(self, request):
        """
        Calculates aggregate metrics for the dashboard without loading all records.
        """
        queryset = Deal.objects.all()

        status_counts = [
            {
                'status': row['deal_status'],
                'count': row['count'],
            }
            for row in queryset.values('deal_status')
            .annotate(count=Count('id'))
            .order_by('deal_status')
        ]
        status_counts_by_fund = [
            {
                'fund': (row['fund'] or '').strip() or 'UNASSIGNED',
                'status': row['deal_status'],
                'count': row['count'],
            }
            for row in queryset.values('fund', 'deal_status')
            .annotate(count=Count('id'))
            .order_by('fund', 'deal_status')
        ]
        fund_counts = [
            {
                'fund': (row['fund'] or '').strip() or 'UNASSIGNED',
                'count': row['count'],
            }
            for row in queryset.values('fund')
            .annotate(count=Count('id'))
            .order_by('fund')
        ]
        priority_counts = [
            {'priority': row['priority'] or 'Unassigned', 'count': row['count']}
            for row in queryset.values('priority').annotate(count=Count('id')).order_by('priority')
        ]
        female_led_counts = [
            {'label': 'Female-led' if row['is_female_led'] else 'Other', 'count': row['count']}
            for row in queryset.values('is_female_led').annotate(count=Count('id')).order_by('is_female_led')
        ]

        analysis_queryset = queryset.annotate(
            dashboard_has_analysis=Exists(
                DealAnalysis.objects.filter(deal_id=OuterRef('pk'))
            )
        )
        analysis_available = analysis_queryset.filter(
            dashboard_has_analysis=True
        ).count()
        analysis_running = analysis_queryset.filter(
            dashboard_has_analysis=False,
            processing_status='processing',
        ).count()
        analysis_failed = analysis_queryset.filter(
            dashboard_has_analysis=False,
            processing_status='failed',
        ).count()
        analysis_not_started = (
            queryset.count()
            - analysis_available
            - analysis_running
            - analysis_failed
        )
        analysis_counts_by_fund = {}
        for row in analysis_queryset.values('fund', 'dashboard_has_analysis', 'processing_status').annotate(count=Count('id')):
            fund = (row['fund'] or '').strip() or 'UNASSIGNED'
            counts = analysis_counts_by_fund.setdefault(
                fund,
                {'available': 0, 'running': 0, 'failed': 0, 'notStarted': 0},
            )
            if row['dashboard_has_analysis']:
                counts['available'] += row['count']
            elif row['processing_status'] == 'processing':
                counts['running'] += row['count']
            elif row['processing_status'] == 'failed':
                counts['failed'] += row['count']
            else:
                counts['notStarted'] += row['count']

        total_value = 0.0
        portfolio_value = 0.0
        for deal_status, funding_ask in queryset.values_list('deal_status', 'funding_ask').iterator(chunk_size=1000):
            parsed_amount = self._parse_funding_ask(funding_ask)
            total_value += parsed_amount
            if deal_status == 'Portfolio':
                portfolio_value += parsed_amount

        return Response({
            'totalDeals': queryset.count(),
            'activeDeals': queryset.filter(deal_status__in=['New', 'Interesting', 'Semi Interesting', 'To Pass']).count(),
            'portfolioDeals': queryset.filter(deal_status='Portfolio').count(),
            'totalValue': total_value,
            'portfolioValue': portfolio_value,
            'statusCounts': status_counts,
            'statusCountsByFund': status_counts_by_fund,
            'fundCounts': fund_counts,
            'priorityCounts': priority_counts,
            'femaleLedCounts': female_led_counts,
            'analysisCounts': {
                'available': analysis_available,
                'running': analysis_running,
                'failed': analysis_failed,
                'notStarted': analysis_not_started,
            },
            'analysisCountsByFund': [
                {'fund': fund, **counts}
                for fund, counts in sorted(analysis_counts_by_fund.items())
            ],
        })

    @action(detail=False, methods=['get'], url_path='document-gaps')
    def document_gaps(self, request):
        """Return folder exceptions based on explicit resolution and the latest scan."""
        queryset = Deal.objects.order_by('title')
        missing_folders = queryset.filter(folder_not_available=False).filter(
            Q(source_onedrive_id__isnull=True) | Q(source_onedrive_id='')
        )
        missing_documents = (
            queryset.exclude(source_onedrive_id__isnull=True)
            .exclude(source_onedrive_id='')
            .exclude(source_drive_id__isnull=True)
            .exclude(source_drive_id='')
            .filter(folder_readable_file_count=0)
        )

        def serialize(items):
            return [
                {
                    'id': str(deal.id),
                    'title': deal.title or 'Untitled deal',
                    'source_onedrive_id': deal.source_onedrive_id,
                    'deal_status': deal.deal_status,
                    'priority': deal.priority,
                }
                for deal in items
            ]

        return Response({
            'counts': {
                'missing_folders': missing_folders.count(),
                'missing_documents': missing_documents.count(),
            },
            'missing_folders': serialize(missing_folders),
            'missing_documents': serialize(missing_documents),
        })

    @action(detail=False, methods=['get', 'post'], url_path='scan-linked-folders')
    def scan_linked_folders(self, request):
        """Start or inspect a read-only OneDrive count refresh for linked deals."""
        from deals.tasks import rescan_linked_deal_folder_async

        active = AIAuditLog.objects.filter(
            source_type="linked_folder_scan_batch",
            status__in=["PENDING", "PROCESSING"],
        ).order_by("-created_at").first()
        if request.method == "GET":
            latest = active or AIAuditLog.objects.filter(
                source_type="linked_folder_scan_batch",
            ).order_by("-created_at").first()
            return Response(_folder_scan_batch_payload(latest))
        if active:
            payload = _folder_scan_batch_payload(active)
            payload["message"] = "A linked-folder scan is already running."
            return Response(payload, status=status.HTTP_200_OK)

        linked_deals = list(
            Deal.objects.exclude(source_onedrive_id__isnull=True)
            .exclude(source_onedrive_id='')
            .exclude(source_drive_id__isnull=True)
            .exclude(source_drive_id='')
            .values('id', 'title')
        )
        now = timezone.now()
        batch = AIRuntimeService.create_audit_log(
            source_type="linked_folder_scan_batch",
            source_id=None,
            context_label="Linked OneDrive folder count refresh",
            status="PENDING" if linked_deals else "COMPLETED",
            is_success=not linked_deals,
            model_used="onedrive-folder-scan",
            system_prompt="Refresh file counts for every linked OneDrive deal folder without running VDR processing.",
            user_prompt=f"Scan {len(linked_deals)} linked deal folders.",
            requested_by=request.user,
            source_metadata={
                "queue_state": "queued" if linked_deals else "completed",
                "queued_count": len(linked_deals),
                "completed_count": 0,
                "failed_count": 0,
                "skipped_count": 0,
                "files_found": 0,
                "readable_files_found": 0,
                "started_at": now.isoformat(),
                "last_progress_at": now.isoformat(),
                "failures": [],
                "scan_mode": "counts_only",
            },
        )
        if not linked_deals:
            batch.completed_at = now
            batch.save(update_fields=["completed_at"])
        else:
            for item in linked_deals:
                rescan_linked_deal_folder_async.apply_async(
                    kwargs={
                        'deal_id': str(item['id']),
                        'batch_audit_id': str(batch.id),
                    },
                    queue='folder_scan',
                )

        payload = _folder_scan_batch_payload(batch)
        payload["message"] = f"Queued count refreshes for {len(linked_deals)} linked deal folders."
        return Response(payload, status=status.HTTP_202_ACCEPTED)

    def get_serializer_class(self):
        # Use lightweight serializer for list views to reduce payload size
        if self.action == 'list':
            return DealListSerializer
        if self.action == 'retrieve':
            return DealDetailSerializer
        if self.action == 'heavy_fields':
            return DealHeavyFieldsSerializer
        return DealSerializer

    def _can_review_contradictions(self, request, deal):
        user = request.user
        if user.is_superuser or user.is_staff:
            return True
        profile = getattr(user, "profile", None)
        if profile is None or profile.is_disabled:
            return False
        return profile.is_admin or deal.responsibility.filter(id=profile.id).exists()

    @staticmethod
    def _receipt_date_state(deal):
        if deal.received_at:
            return 'CANONICAL'
        suggestions = list(deal.receipt_date_suggestions.all())
        active = [item for item in suggestions if item.status in {'PENDING', 'CONFLICT'}]
        if len({item.proposed_date for item in active}) > 1 or any(item.status == 'CONFLICT' for item in active):
            return 'CONFLICTING'
        if active:
            return 'SUGGESTED'
        if suggestions and all(item.status == 'REJECTED' for item in suggestions):
            return 'REJECTED'
        return 'UNKNOWN'

    @staticmethod
    def _serialize_receipt_suggestion(suggestion):
        reviewer = suggestion.reviewed_by
        reviewer_profile = getattr(reviewer, 'profile', None) if reviewer else None
        return {
            'id': str(suggestion.id),
            'proposed_date': suggestion.proposed_date.isoformat(),
            'source_type': suggestion.source_type,
            'source_id': suggestion.source_id,
            'evidence': suggestion.evidence,
            'confidence': suggestion.confidence,
            'status': suggestion.status,
            'review_note': suggestion.review_note,
            'reviewed_at': suggestion.reviewed_at.isoformat() if suggestion.reviewed_at else None,
            'reviewed_by': ({
                'id': reviewer.id,
                'name': getattr(reviewer_profile, 'name', None) or reviewer.get_username(),
            } if reviewer else None),
            'created_at': suggestion.created_at.isoformat(),
        }

    def _serialize_receipt_remediation(self, deal):
        return {
            'id': str(deal.id),
            'title': deal.title,
            'fund': deal.fund,
            'received_at': deal.received_at.isoformat() if deal.received_at else None,
            'updated_at': deal.updated_at.isoformat(),
            'date_state': self._receipt_date_state(deal),
            'suggestions': [
                self._serialize_receipt_suggestion(item)
                for item in deal.receipt_date_suggestions.all()
            ],
        }

    @action(detail=False, methods=['get'], url_path='receipt-date-remediation')
    def receipt_date_remediation_list(self, request):
        queryset = Deal.objects.filter(received_at__isnull=True).prefetch_related(
            'receipt_date_suggestions__reviewed_by__profile'
        )
        fund = request.query_params.get('fund')
        if fund:
            if fund not in {'FUND1', 'FUND2', 'FUND3'}:
                return Response({'error': 'fund must be FUND1, FUND2, or FUND3.'}, status=400)
            queryset = filter_by_fund_alias(queryset, fund)
        search = str(request.query_params.get('search') or '').strip()
        if search:
            queryset = queryset.filter(title__icontains=search)
        profile = getattr(request.user, 'profile', None)
        if not (request.user.is_superuser or request.user.is_staff or (profile and profile.is_admin)):
            if profile is None or profile.is_disabled:
                return Response({'error': 'An active analyst profile is required.'}, status=403)
            queryset = queryset.filter(responsibility=profile)
        rows = [self._serialize_receipt_remediation(deal) for deal in queryset.order_by('fund', 'title', 'id')]
        state_filter = request.query_params.get('status')
        if state_filter:
            valid = {'SUGGESTED', 'CONFLICTING', 'REJECTED', 'UNKNOWN'}
            if state_filter not in valid:
                return Response({'error': f'status must be one of {", ".join(sorted(valid))}.'}, status=400)
            rows = [row for row in rows if row['date_state'] == state_filter]
        counts = {
            state: sum(1 for row in rows if row['date_state'] == state)
            for state in ('SUGGESTED', 'CONFLICTING', 'REJECTED', 'UNKNOWN')
        }
        fund_counts = {
            value: sum(1 for row in rows if row['fund'] == value)
            for value in ('FUND1', 'FUND2', 'FUND3')
        }
        page = self.paginate_queryset(rows)
        response = self.get_paginated_response(page) if page is not None else Response({'count': len(rows), 'results': rows})
        response.data['counts'] = counts
        response.data['fund_counts'] = fund_counts
        return response

    @action(detail=True, methods=['post'], url_path='receipt-date-suggestions')
    def receipt_date_suggestions(self, request, pk=None):
        deal = self.get_object()
        if not self._can_review_contradictions(request, deal):
            return Response({'error': 'Only deal-responsible analysts or administrators can add date evidence.'}, status=403)
        if deal.received_at:
            return Response({'error': 'This deal already has a canonical receipt date.'}, status=409)
        source_type = str(request.data.get('source_type') or 'ANALYST').upper()
        if source_type == 'SOURCE_EMAIL':
            suggestion, created = ReceiptDateEvidenceService.propose_from_linked_email(deal)
            if suggestion is None:
                return Response({'error': 'No linked source email with a received timestamp was found.'}, status=400)
        else:
            proposed_date = parse_date(str(request.data.get('proposed_date') or ''))
            evidence_text = str(request.data.get('evidence') or '').strip()
            source_id = str(request.data.get('source_id') or '').strip()
            if proposed_date is None or not evidence_text or not source_id:
                return Response({'error': 'proposed_date, source_id, and evidence are required.'}, status=400)
            try:
                suggestion, created = ReceiptDateEvidenceService.propose(
                    deal=deal,
                    proposed_date=proposed_date,
                    source_type=source_type,
                    source_id=source_id,
                    evidence={'description': evidence_text, 'entered_by': request.user.id},
                    confidence=float(request.data.get('confidence', 1.0)),
                )
            except (TypeError, ValueError) as error:
                return Response({'error': str(error)}, status=400)
        return Response(
            {'created': created, 'suggestion': self._serialize_receipt_suggestion(suggestion)},
            status=status.HTTP_201_CREATED if created else status.HTTP_200_OK,
        )

    @action(
        detail=True,
        methods=['patch'],
        url_path=r'receipt-date-suggestions/(?P<suggestion_id>[^/.]+)',
    )
    def review_receipt_date_suggestion(self, request, pk=None, suggestion_id=None):
        decision = str(request.data.get('decision') or '').upper()
        if decision not in {'ACCEPT', 'REJECT'}:
            return Response({'error': 'decision must be ACCEPT or REJECT.'}, status=400)
        expected_updated_at = parse_datetime(str(request.data.get('expected_updated_at') or ''))
        if expected_updated_at is None:
            return Response({'error': 'expected_updated_at must be a valid ISO-8601 datetime.'}, status=400)
        with transaction.atomic():
            deal = Deal.objects.select_for_update().filter(pk=pk).first()
            if deal is None:
                return Response({'error': 'Deal was not found.'}, status=404)
            if not self._can_review_contradictions(request, deal):
                return Response({'error': 'Only deal-responsible analysts or administrators can review date evidence.'}, status=403)
            if deal.updated_at != expected_updated_at:
                return Response({'error': 'The deal changed after this evidence was loaded.', 'current_updated_at': deal.updated_at.isoformat()}, status=409)
            suggestion = DealReceiptDateSuggestion.objects.select_for_update().filter(
                id=suggestion_id,
                deal=deal,
            ).first()
            if suggestion is None:
                return Response({'error': 'Suggestion was not found for this deal.'}, status=404)
            if suggestion.status in {'ACCEPTED', 'REJECTED'}:
                return Response({'error': 'This suggestion has already been reviewed.'}, status=409)
            now = timezone.now()
            note = str(request.data.get('note') or '').strip()
            if decision == 'ACCEPT':
                if deal.received_at:
                    return Response({'error': 'This deal already has a canonical receipt date.'}, status=409)
                conflicts = DealReceiptDateSuggestion.objects.select_for_update().filter(
                    deal=deal,
                    status__in=['PENDING', 'CONFLICT'],
                ).exclude(proposed_date=suggestion.proposed_date)
                if conflicts.exists() and request.data.get('resolve_conflict') is not True:
                    return Response({'error': 'Conflicting candidate dates require explicit conflict resolution.'}, status=409)
                previous_date = deal.received_at
                deal.received_at = suggestion.proposed_date
                deal.save(update_fields=['received_at', 'updated_at'])
                suggestion.status = 'ACCEPTED'
                suggestion.reviewed_by = request.user
                suggestion.reviewed_at = now
                suggestion.review_note = note
                suggestion.save(update_fields=['status', 'reviewed_by', 'reviewed_at', 'review_note', 'updated_at'])
                conflicts.update(status='REJECTED', reviewed_by=request.user, reviewed_at=now, review_note='Rejected during explicit conflict resolution.')
                audit = DealReceiptDateAudit.objects.create(
                    deal=deal,
                    suggestion=suggestion,
                    previous_date=previous_date,
                    new_date=suggestion.proposed_date,
                    source_type=suggestion.source_type,
                    source_id=suggestion.source_id,
                    evidence=suggestion.evidence,
                    reviewer=request.user,
                )
                return Response({'deal': self._serialize_receipt_remediation(deal), 'audit_id': str(audit.id)})
            suggestion.status = 'REJECTED'
            suggestion.reviewed_by = request.user
            suggestion.reviewed_at = now
            suggestion.review_note = note
            suggestion.save(update_fields=['status', 'reviewed_by', 'reviewed_at', 'review_note', 'updated_at'])
            remaining = DealReceiptDateSuggestion.objects.filter(deal=deal, status__in=['PENDING', 'CONFLICT'])
            remaining.update(status=('CONFLICT' if remaining.values('proposed_date').distinct().count() > 1 else 'PENDING'))
        return Response({'deal': self._serialize_receipt_remediation(deal)})

    @action(detail=False, methods=['get'], url_path='fund-classification-summary')
    def fund_classification_summary(self, request):
        queryset = Deal.objects.all()
        user = request.user
        if not (user.is_superuser or user.is_staff):
            profile = getattr(user, 'profile', None)
            if profile is None or profile.is_disabled:
                return Response(
                    {'error': 'An active analyst profile is required.'},
                    status=status.HTTP_403_FORBIDDEN,
                )
            if not profile.is_admin:
                queryset = queryset.filter(responsibility=profile)
        fund = request.query_params.get('fund')
        if fund:
            if fund not in {'FUND1', 'FUND2', 'FUND3'}:
                return Response(
                    {'error': 'fund must be FUND1, FUND2, or FUND3.'},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            queryset = filter_by_fund_alias(queryset, fund)
        counts = {
            state: queryset.filter(fund_classification_state=state).count()
            for state in FundClassificationState.values
        }
        counts['total'] = sum(counts.values())
        return Response({'counts': counts, 'fund': fund})

    @action(detail=True, methods=['patch'], url_path='fund-classification')
    def fund_classification(self, request, pk=None):
        target_fund = str(request.data.get('fund') or '').upper()
        if target_fund not in {'FUND1', 'FUND2', 'FUND3'}:
            return Response(
                {'error': 'fund must be FUND1, FUND2, or FUND3.'},
                status=status.HTTP_400_BAD_REQUEST,
            )
        expected_updated_at = parse_datetime(str(request.data.get('expected_updated_at') or ''))
        if expected_updated_at is None:
            return Response(
                {'error': 'expected_updated_at must be a valid ISO-8601 datetime.'},
                status=status.HTTP_400_BAD_REQUEST,
            )
        source_id = str(request.data.get('source_id') or '').strip()

        with transaction.atomic():
            deal = Deal.objects.select_for_update().filter(pk=pk).first()
            if deal is None:
                return Response({'error': 'Deal was not found.'}, status=status.HTTP_404_NOT_FOUND)
            if not self._can_review_contradictions(request, deal):
                return Response(
                    {'error': 'Only deal-responsible analysts or administrators can review fund classification.'},
                    status=status.HTTP_403_FORBIDDEN,
                )
            if deal.updated_at != expected_updated_at:
                return Response(
                    {
                        'error': 'The deal changed after this classification was loaded.',
                        'current_updated_at': deal.updated_at.isoformat(),
                    },
                    status=status.HTTP_409_CONFLICT,
                )
            deal.fund = target_fund
            deal.fund_classification_state = FundClassificationState.EXPLICIT
            deal.fund_classification_source_type = FundClassificationSourceType.ANALYST_REVIEW
            deal.fund_classification_source_id = source_id or f'analyst-review:{deal.id}'
            deal.fund_classification_reviewed_by = request.user
            deal.fund_classification_reviewed_at = timezone.now()
            deal.save(update_fields=[
                'fund', 'fund_classification_state',
                'fund_classification_source_type', 'fund_classification_source_id',
                'fund_classification_reviewed_by', 'fund_classification_reviewed_at',
                'updated_at',
            ])
        return Response(DealListSerializer(deal, context={'request': request}).data)

    @staticmethod
    def _pass_reason_remediation_queryset(user):
        queryset = Deal.objects.filter(deal_status='Passed').annotate(
            normalized_pass_reason=Trim(
                Coalesce('reasons_for_passing', Value(''), output_field=CharField())
            )
        ).filter(normalized_pass_reason='')
        if user.is_superuser or user.is_staff:
            return queryset
        profile = getattr(user, 'profile', None)
        if profile is None or profile.is_disabled:
            return queryset.none()
        if profile.is_admin:
            return queryset
        return queryset.filter(responsibility=profile)

    @staticmethod
    def _serialize_pass_reason_remediation(deal):
        latest_audit = deal.pass_reason_remediation_audits.select_related(
            'actor', 'actor__profile'
        ).first()
        actor = None
        if latest_audit and latest_audit.actor:
            profile = getattr(latest_audit.actor, 'profile', None)
            actor = {
                'id': latest_audit.actor_id,
                'name': getattr(profile, 'name', None) or latest_audit.actor.get_username(),
                'email': getattr(profile, 'email', None) or latest_audit.actor.email,
            }
        remediation_task = deal.tasks.filter(
            title__startswith='Add reason for passing:'
        ).order_by('-created_at').first()
        return {
            'id': str(deal.id),
            'title': deal.title,
            'fund': deal.fund,
            'deal_status': deal.deal_status,
            'reasons_for_passing': deal.reasons_for_passing,
            'updated_at': deal.updated_at.isoformat(),
            'last_remediation': ({
                'actor': actor,
                'created_at': latest_audit.created_at.isoformat(),
            } if latest_audit else None),
            'remediation_task': ({
                'id': str(remediation_task.id),
                'title': remediation_task.title,
                'status': remediation_task.status,
            } if remediation_task else None),
        }

    @action(
        detail=False,
        methods=['get'],
        url_path='pass-reason-remediation',
        url_name='pass-reason-remediation-list',
    )
    def pass_reason_remediation_list(self, request):
        queryset = self._pass_reason_remediation_queryset(request.user)
        fund = request.query_params.get('fund')
        allowed_funds = {'FUND1', 'FUND2', 'FUND3'}
        if fund and fund not in allowed_funds:
            return Response(
                {'error': 'fund must be FUND1, FUND2, or FUND3.'},
                status=status.HTTP_400_BAD_REQUEST,
            )
        counts = {fund_name: queryset.filter(fund=fund_name).count() for fund_name in sorted(allowed_funds)}
        counts['total'] = sum(counts.values())
        if fund:
            queryset = queryset.filter(fund=fund)
        search = (request.query_params.get('search') or '').strip()
        if search:
            queryset = queryset.filter(title__icontains=search)
        queryset = queryset.order_by('fund', 'title', 'id')
        page = self.paginate_queryset(queryset)
        rows = [
            self._serialize_pass_reason_remediation(deal)
            for deal in (page if page is not None else queryset)
        ]
        if page is None:
            return Response({'count': len(rows), 'results': rows, 'counts': counts})
        response = self.get_paginated_response(rows)
        response.data['counts'] = counts
        return response

    @action(
        detail=True,
        methods=['patch'],
        url_path='pass-reason-remediation',
        url_name='pass-reason-remediation-detail',
    )
    def pass_reason_remediation(self, request, pk=None):
        reason = str(request.data.get('reason') or '').strip()
        if not reason:
            return Response(
                {'error': 'A non-whitespace reason is required.'},
                status=status.HTTP_400_BAD_REQUEST,
            )
        expected_raw = request.data.get('expected_updated_at')
        expected_updated_at = parse_datetime(str(expected_raw or ''))
        if expected_updated_at is None:
            return Response(
                {'error': 'expected_updated_at must be a valid ISO-8601 datetime.'},
                status=status.HTTP_400_BAD_REQUEST,
            )

        with transaction.atomic():
            deal = Deal.objects.select_for_update().filter(pk=pk).first()
            if deal is None:
                return Response(
                    {'error': 'Deal was not found.'},
                    status=status.HTTP_404_NOT_FOUND,
                )
            allowed = self._pass_reason_remediation_queryset(request.user).filter(pk=deal.pk).exists()
            if not allowed:
                profile = getattr(request.user, 'profile', None)
                can_access = (
                    request.user.is_superuser
                    or request.user.is_staff
                    or bool(profile and not profile.is_disabled and (
                        profile.is_admin or deal.responsibility.filter(id=profile.id).exists()
                    ))
                )
                if not can_access:
                    return Response(
                        {'error': 'You do not have permission to remediate this deal.'},
                        status=status.HTTP_403_FORBIDDEN,
                    )
                return Response(
                    {'error': 'This deal is no longer eligible for pass-reason remediation.'},
                    status=status.HTTP_409_CONFLICT,
                )
            if deal.updated_at != expected_updated_at:
                return Response(
                    {
                        'error': 'The deal changed after this queue entry was loaded.',
                        'current_updated_at': deal.updated_at.isoformat(),
                    },
                    status=status.HTTP_409_CONFLICT,
                )

            previous_reason = deal.reasons_for_passing
            serializer = DealSerializer(
                deal,
                data={'reasons_for_passing': reason},
                partial=True,
                context={'request': request},
            )
            serializer.is_valid(raise_exception=True)
            updated = serializer.save()
            audit = DealPassReasonRemediationAudit.objects.create(
                deal=updated,
                actor=request.user,
                previous_reason=previous_reason,
                new_reason=reason,
                deal_updated_at=updated.updated_at,
            )

        return Response({
            'deal': self._serialize_pass_reason_remediation(updated),
            'audit': {
                'id': str(audit.id),
                'actor_id': audit.actor_id,
                'created_at': audit.created_at.isoformat(),
            },
        })

    @action(detail=True, methods=["get", "post"])
    def research_discovery(self, request, pk=None):
        deal = self.get_object()
        from .services.research_discovery import ResearchDiscoveryCoordinator

        if request.method == "POST":
            if not self._can_review_contradictions(request, deal):
                return Response(
                    {
                        "error": (
                            "Only deal-responsible analysts or administrators "
                            "can refresh research discovery."
                        )
                    },
                    status=status.HTTP_403_FORBIDDEN,
                )
            run, created = ResearchDiscoveryCoordinator.enqueue(
                deal=deal,
                trigger=SectorResearchDiscoveryRun.Trigger.MANUAL,
                requested_by=request.user,
            )
            return Response(
                {
                    "created": created,
                    "run": SectorResearchDiscoveryRunSerializer(run).data,
                },
                status=(
                    status.HTTP_202_ACCEPTED
                    if created
                    else status.HTTP_200_OK
                ),
            )

        valid_document_types = {
            choice
            for choice, _label in SectorResearchRecommendation.DocumentType.choices
        }
        valid_accessibility = {
            choice
            for choice, _label in SectorResearchRecommendation.Accessibility.choices
        }
        document_type = request.query_params.get("document_type")
        accessibility = request.query_params.get("accessibility")
        if document_type and document_type not in valid_document_types:
            return Response(
                {"error": "Invalid document_type filter."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        if accessibility and accessibility not in valid_accessibility:
            return Response(
                {"error": "Invalid accessibility filter."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        recommendations = deal.research_recommendations.all()
        if document_type:
            recommendations = recommendations.filter(
                document_type=document_type
            )
        if accessibility:
            recommendations = recommendations.filter(
                accessibility=accessibility
            )
        latest_run = deal.research_discovery_runs.first()
        current_hash = ResearchDiscoveryCoordinator.context_hash(deal)
        return Response(
            {
                "run": (
                    SectorResearchDiscoveryRunSerializer(latest_run).data
                    if latest_run
                    else None
                ),
                "context_stale": bool(
                    latest_run and latest_run.context_hash != current_hash
                ),
                "recommendations": SectorResearchRecommendationSerializer(
                    recommendations[:100],
                    many=True,
                ).data,
            }
        )

    @action(
        detail=True,
        methods=["post"],
        url_path=r"research-acquisition/(?P<recommendation_id>[^/.]+)/acquire",
    )
    def acquire_research(self, request, pk=None, recommendation_id=None):
        deal = self.get_object()
        if not self._can_review_contradictions(request, deal):
            return Response({"error": "Only deal-responsible analysts or administrators can acquire research."}, status=403)
        if request.data.get("approved") is not True:
            return Response({"error": "Explicit approval is required before network and storage work begins."}, status=400)
        recommendation = SectorResearchRecommendation.objects.filter(
            id=recommendation_id,
            deal=deal,
        ).first()
        if recommendation is None:
            return Response({"error": "Research recommendation was not found for this deal."}, status=404)
        if recommendation.accessibility != SectorResearchRecommendation.Accessibility.AVAILABLE:
            return Response({"error": "Only currently verified public recommendations can be acquired."}, status=409)
        with transaction.atomic():
            acquisition, created = SectorResearchAcquisition.objects.select_for_update().get_or_create(
                recommendation=recommendation,
                defaults={
                    "deal": deal,
                    "approved_by": request.user,
                    "source_url": recommendation.canonical_url,
                },
            )
            active = {
                SectorResearchAcquisition.Status.QUEUED,
                SectorResearchAcquisition.Status.DOWNLOADING,
                SectorResearchAcquisition.Status.ATTACHED,
                SectorResearchAcquisition.Status.EXTRACTING,
            }
            if not created and acquisition.status in active | {
                SectorResearchAcquisition.Status.COMPLETED,
                SectorResearchAcquisition.Status.PARTIAL,
            }:
                return Response({"created": False, "acquisition": SectorResearchAcquisitionSerializer(acquisition).data})
            from ai_orchestrator.services.runtime import AIRuntimeService
            audit = AIRuntimeService.create_audit_log(
                source_type="sector_research_acquisition",
                source_id=str(recommendation.id),
                context_label=f"Approved research acquisition — {recommendation.title}",
                status="PENDING",
                is_success=False,
                requested_by=request.user,
                source_metadata={
                    "deal_id": str(deal.id),
                    "recommendation_id": str(recommendation.id),
                    "source_url": recommendation.canonical_url,
                    "explicit_approval": True,
                },
            )
            acquisition.status = SectorResearchAcquisition.Status.QUEUED
            acquisition.approved_by = request.user
            acquisition.audit_log = audit
            acquisition.document = None
            acquisition.error_code = ""
            acquisition.error_detail = ""
            acquisition.completed_at = None
            acquisition.save()
        from .tasks import acquire_sector_research_task
        try:
            queued = acquire_sector_research_task.delay(str(acquisition.id))
            acquisition.celery_task_id = str(queued.id or "")
            acquisition.save(update_fields=["celery_task_id", "updated_at"])
        except Exception as error:
            acquisition.status = SectorResearchAcquisition.Status.FAILED
            acquisition.error_code = "QUEUE_FAILED"
            acquisition.error_detail = str(error)
            acquisition.completed_at = timezone.now()
            acquisition.save()
        return Response(
            {"created": True, "acquisition": SectorResearchAcquisitionSerializer(acquisition).data},
            status=202 if acquisition.status == SectorResearchAcquisition.Status.QUEUED else 503,
        )

    @action(
        detail=True,
        methods=["get", "patch"],
        url_path=r"research-acquisitions/(?P<acquisition_id>[^/.]+)",
    )
    def research_acquisition(self, request, pk=None, acquisition_id=None):
        deal = self.get_object()
        if not self._can_review_contradictions(request, deal):
            return Response({"error": "Only deal-responsible analysts or administrators can inspect acquisitions."}, status=403)
        acquisition = SectorResearchAcquisition.objects.select_related("document", "audit_log").filter(
            id=acquisition_id,
            deal=deal,
        ).first()
        if acquisition is None:
            return Response({"error": "Research acquisition was not found for this deal."}, status=404)
        if request.method == "PATCH":
            with transaction.atomic():
                acquisition = SectorResearchAcquisition.objects.select_for_update().get(pk=acquisition.pk)
                action_name = str(request.data.get("action") or "").upper()
                if action_name != "CANCEL" or acquisition.status != SectorResearchAcquisition.Status.QUEUED:
                    return Response({"error": "Only a queued acquisition can be cancelled."}, status=409)
                acquisition.status = SectorResearchAcquisition.Status.CANCELLED
                acquisition.completed_at = timezone.now()
                acquisition.save(update_fields=["status", "completed_at", "updated_at"])
        return Response(SectorResearchAcquisitionSerializer(acquisition).data)

    @action(detail=True, methods=["get"], url_path="contradiction-status")
    def contradiction_status(self, request, pk=None):
        deal = self.get_object()
        latest = AIAuditLog.objects.filter(
            source_type="deal_contradiction_detection", source_id=str(deal.id),
        ).order_by("-created_at", "-id").first()
        active_count = deal.contradictions.exclude(review_status="DISMISSED").count()
        state = "not_checked"
        if latest:
            if latest.status == "COMPLETED" and latest.is_success:
                state = "completed"
            elif latest.status in {"PENDING", "PROCESSING"}:
                state = "running"
            else:
                state = "failed"
        return Response({
            "state": state,
            "active_count": active_count,
            "last_checked_at": latest.completed_at if latest and state == "completed" else None,
        })

    @action(detail=True, methods=["get", "patch"])
    def contradictions(self, request, pk=None):
        deal = self.get_object()
        queryset = deal.contradictions.select_related(
            "reviewed_by",
            "audit_log",
        ).all()

        if request.method == "GET":
            review_status = request.query_params.get("status")
            classification = request.query_params.get("classification")
            if review_status:
                valid_statuses = {
                    choice
                    for choice, _label in DealContradiction.ReviewStatus.choices
                }
                if review_status not in valid_statuses:
                    return Response(
                        {"error": "status must be UNREVIEWED, CONFIRMED, or DISMISSED."},
                        status=status.HTTP_400_BAD_REQUEST,
                    )
                queryset = queryset.filter(review_status=review_status)
            if classification:
                queryset = queryset.filter(classification=classification)
            return Response(
                DealContradictionSerializer(
                    queryset,
                    many=True,
                    context={"request": request},
                ).data
            )

        if not self._can_review_contradictions(request, deal):
            return Response(
                {"error": "Only deal-responsible analysts or administrators can review contradictions."},
                status=status.HTTP_403_FORBIDDEN,
            )
        contradiction_id = request.data.get("id")
        if not contradiction_id:
            return Response(
                {"error": "id is required."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        contradiction = queryset.filter(id=contradiction_id).first()
        if contradiction is None:
            return Response(
                {"error": "Contradiction was not found for this deal."},
                status=status.HTTP_404_NOT_FOUND,
            )
        serializer = DealContradictionSerializer(
            contradiction,
            data=request.data,
            partial=True,
            context={"request": request},
        )
        serializer.is_valid(raise_exception=True)
        serializer.save()
        return Response(serializer.data)
    
    @action(detail=True, methods=['get'], url_path='financial-snapshot')
    def financial_snapshot(self, request, pk=None):
        deal = self.get_object()
        record = deal.financial_snapshots.first()
        if not record:
            return Response({'coverage': {'status': 'unknown'}, 'cells': [], 'issues': [], 'snapshot_id': None})
        return Response({**record.payload, 'snapshot_id': str(record.id), 'generated_at': record.created_at.isoformat()})

    @action(detail=True, methods=['post'], url_path='financial-fact-review')
    @transaction.atomic
    def financial_fact_review(self, request, pk=None):
        deal = self.get_object()
        if not self._can_review_contradictions(request, deal):
            return Response({'error':'Only deal-responsible analysts or administrators can review financial facts.'}, status=403)
        from .models import FinancialFact, FinancialFactReview
        from .services.financial_snapshot import snapshot_for_deal, period_from_headers, units_from_labels
        Deal.objects.select_for_update().get(pk=deal.pk)
        current = deal.financial_snapshots.first()
        if not current or request.data.get('snapshot_id') != str(current.id):
            return Response({'error':'Financial sources changed. Refresh before reviewing.'},status=409)
        fact = FinancialFact.objects.filter(pk=request.data.get('fact_id'),run__deal=deal).select_related('run').first()
        versions = {run['document_id']:run['source_hash'] for run in current.payload['runs']}
        if not fact or versions.get(str(fact.run.document_id)) != fact.run.source_hash:
            return Response({'error':'Fact is not in this source version.'},status=404)
        reason = request.data.get('reason')
        mapping = request.data.get('mapping')
        if not isinstance(reason,str) or not reason.strip() or not isinstance(mapping,dict):
            return Response({'error':'A mapping and review reason are required.'},status=400)
        if set(mapping) - {'metric','period_header','unit_label','basis','entity','scenario'}:
            return Response({'error':'Source values and formulas cannot be overwritten.'},status=400)
        resolved = {}
        if 'metric' in mapping:
            if not isinstance(mapping['metric'],str) or not re.fullmatch(r'[a-z][a-z0-9_]{0,79}', mapping['metric']):
                return Response({'error':'Invalid metric key.'},status=400)
            resolved['metric'] = mapping['metric']
        for key in ['period_header','unit_label']:
            if key in mapping and not isinstance(mapping[key],str): return Response({'error':'Invalid '+key},status=400)
        if 'period_header' in mapping:
            resolved['period'] = period_from_headers([mapping['period_header']])
            if resolved['period']['scope']=='unknown': return Response({'error':'An explicit period is required.'},status=400)
        if 'unit_label' in mapping:
            resolved['units'] = units_from_labels([mapping['unit_label']])
            if not resolved['units']['scale'] or not resolved['units']['currency']: return Response({'error':'Explicit currency and scale are required.'},status=400)
        if 'basis' in mapping:
            if mapping['basis'] not in {'standalone','consolidated','unknown'}: return Response({'error':'Invalid reporting basis.'},status=400)
            resolved['basis'] = mapping['basis']
        for key in ['entity','scenario']:
            if key in mapping:
                if not isinstance(mapping[key],str) or not mapping[key].strip() or len(mapping[key])>200: return Response({'error':'Invalid '+key},status=400)
                resolved[key] = mapping[key]
        review = FinancialFactReview.objects.create(deal=deal, fact=fact, actor=request.user, mapping=resolved, reason=reason.strip())
        snapshot = snapshot_for_deal(deal)
        return Response({'review_id':str(review.id),'snapshot_id':snapshot['id'],'coverage':snapshot['coverage']})

    @action(detail=True, methods=['get'], url_path='financial-facts')
    def financial_facts(self, request, pk=None):
        deal = self.get_object()
        from .models import FinancialFact
        snapshot_id = request.query_params.get('snapshot_id')
        records = deal.financial_snapshots.all()
        try:
            record = records.filter(pk=snapshot_id).first() if snapshot_id else records.first()
        except (ValueError, DjangoValidationError):
            return Response({'error': 'Invalid snapshot ID.'}, status=400)
        if not record:
            return Response({'count': 0, 'results': [], 'next': None})
        sources = Q(pk__in=[])
        for source in record.payload['runs']:
            sources |= Q(run__document_id=source['document_id'], run__source_hash=source['source_hash'])
        facts = FinancialFact.objects.filter(sources, run__deal=deal).order_by('id')
        class FactPagination(PageNumberPagination):
            page_size = 100
            page_size_query_param = 'page_size'
            max_page_size = 500
        paginator = FactPagination()
        page = paginator.paginate_queryset(facts, request, view=self)
        return paginator.get_paginated_response([fact.payload for fact in page])

    @action(detail=True, methods=['get'])
    def heavy_fields(self, request, pk=None):
        """
        Retrieve heavy fields (thinking, extracted_text, analysis_history)
        lazily for forensic details.
        """
        deal = self.get_object()
        serializer = self.get_serializer(deal)
        data = serializer.data

        include_extracted_text = request.query_params.get('include_extracted_text', 'true').lower() == 'true'
        include_thinking = request.query_params.get('include_thinking', 'true').lower() == 'true'

        if not include_extracted_text:
            data.pop('extracted_text', None)

        if not include_thinking:
            data.pop('thinking', None)

        return Response(data)

    @action(detail=True, methods=['patch'])
    @transaction.atomic
    def update_analysis_report(self, request, pk=None):
        """
        Persist analyst edits to a stored analysis report, or to deal_summary
        when the report is only the legacy fallback summary.
        """
        deal = self.get_object()
        deal = Deal.objects.select_for_update().get(pk=deal.pk)
        report = request.data.get('report')
        selection_token = request.data.get('selection_confirmation_token')
        if not isinstance(report, str) and not selection_token:
            return Response({"error": "report must be a string"}, status=400)

        version = request.data.get('version')
        analysis = None
        if version not in (None, ''):
            try:
                analysis = deal.analyses.filter(version=int(version)).order_by('-created_at').first()
            except (TypeError, ValueError):
                return Response({"error": "version must be a number"}, status=400)

        if selection_token:
            import hashlib
            from django.core import signing
            from deals.services.analysis_section_rewrite import AnalysisSectionRewriteService

            try:
                signed = signing.loads(selection_token, salt="analysis-section-rewrite", max_age=3600)
                patch = signed.get("selection_patch")
                if signed.get("deal_id") != str(deal.id) or not isinstance(patch, dict):
                    raise signing.BadSignature
                analysis, source = AnalysisSectionRewriteService.selection_report(deal, signed.get("version"))
                digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
                if signed.get("report_sha256") != digest:
                    raise ValueError("The report changed after the preview. Select the passage again.")
                start, end = patch["start"], patch["end"]
                report = source[:start] + patch["replacement"] + source[end:]
            except (signing.BadSignature, TypeError):
                return Response({"error": "The selection preview is invalid or expired."}, status=400)
            except ValueError as exc:
                return Response({"error": str(exc)}, status=409)

        before_report = source if selection_token else (
            ((analysis.analysis_json or {}).get('analyst_report') if analysis else deal.deal_summary) or ''
        )
        expected_snapshot = request.data.get('expected_financial_snapshot_id')
        current_snapshot = deal.financial_snapshots.first()
        if expected_snapshot is not None and str(current_snapshot.id if current_snapshot else '') != str(expected_snapshot):
            return Response({'error': 'Financial sources changed. Refresh before saving.'}, status=409)
        expected_hash = request.data.get('expected_report_sha256')
        if current_snapshot and not expected_hash and not selection_token:
            return Response({'error':'Refresh the report and send expected_report_sha256 before saving.'}, status=409)
        if expected_hash is not None:
            from deals.services.report_assembly import report_text_fingerprints

            if not isinstance(expected_hash, str) or not re.fullmatch(r'[0-9a-f]{64}', expected_hash):
                return Response({"error": "expected_report_sha256 must be a SHA-256 hex digest"}, status=400)
            analysis_json = analysis.analysis_json if analysis and isinstance(analysis.analysis_json, dict) else {}
            snapshot = analysis_json.get('canonical_snapshot')
            current_report = (
                snapshot.get('analyst_report')
                if isinstance(snapshot, dict) and isinstance(snapshot.get('analyst_report'), str)
                else analysis_json.get('analyst_report')
            ) or deal.deal_summary or ''
            if expected_hash not in report_text_fingerprints(current_report):
                return Response(
                    {"error": "The report changed while the rewrite was running. Refresh it before saving."},
                    status=status.HTTP_409_CONFLICT,
                )

        if analysis:
            analysis_json = analysis.analysis_json if isinstance(analysis.analysis_json, dict) else {}
            analysis_json['analyst_report'] = report
            canonical_snapshot = analysis_json.get('canonical_snapshot')
            if isinstance(canonical_snapshot, dict):
                canonical_snapshot['analyst_report'] = report
                analysis_json['canonical_snapshot'] = canonical_snapshot
            analysis.analysis_json = analysis_json
            analysis.save(update_fields=['analysis_json'])

            if deal.latest_analysis and deal.latest_analysis.id == analysis.id:
                deal.deal_summary = report
                deal.save(update_fields=['deal_summary'])
        else:
            deal.deal_summary = report
            deal.save(update_fields=['deal_summary'])
            from work_items.services import sync_deal_suggestions
            sync_deal_suggestions(deal, None)

        from .services.financial_snapshot import record_report_revision
        financial_validation = record_report_revision(deal, analysis, before_report, report, actor=request.user)
        if analysis and financial_validation:
            payload = dict(analysis.analysis_json or {})
            payload['financial_validation'] = financial_validation
            analysis.analysis_json = payload
            analysis.save(update_fields=['analysis_json'])
        deal.refresh_from_db()
        return Response({
            "financial_validation": financial_validation,
            "status": "saved",
            "deal_summary": deal.deal_summary,
            "current_analysis": deal.current_analysis,
            "analysis_history": deal.analysis_history,
        })

    @action(detail=True, methods=['post'])
    def rewrite_analysis_section(self, request, pk=None):
        """
        Preview one analysis report section rewrite, then persist only after a
        separate signed confirmation request.
        """
        deal = self.get_object()
        section_markdown = request.data.get('section_markdown')
        section_title = request.data.get('section_title')
        instruction = request.data.get('instruction')
        full_report = request.data.get('full_report')
        rewrite_scope = request.data.get('rewrite_scope', 'section')
        if rewrite_scope not in ('section', 'financial_table', 'selection'):
            return Response({'error': 'Invalid rewrite_scope.'}, status=400)
        if rewrite_scope == 'financial_table':
            from deals.services.analysis_section_rewrite import AnalysisSectionRewriteService
            if AnalysisSectionRewriteService.published_section_title(section_title) != 'Key Financials':
                return Response({'error': 'Table rewrites are available only for Key Financials.'}, status=400)
            try:
                from deals.services.financial_table_rewrite import locate_main_financial_table
                selected, _, _ = AnalysisSectionRewriteService.locate_section(full_report or '', section_title)
                locate_main_financial_table(selected)
            except (ValueError, TypeError) as exc:
                return Response({'error': str(exc)}, status=400)

        for field_name, value in (
            ('section_markdown', section_markdown),
            ('section_title', section_title),
            ('instruction', instruction),
            ('full_report', full_report),
        ):
            if not isinstance(value, str):
                return Response({"error": f"{field_name} must be a string"}, status=400)

        section_markdown = section_markdown.strip()
        section_title = section_title.strip() or "Untitled Section"
        instruction = instruction.strip()
        if rewrite_scope == 'financial_table' and not instruction:
            instruction = 'Regenerate the main financial table from indexed sources using the existing Key Financials prompt.'
        full_report = full_report.strip()

        if not section_markdown:
            return Response({"error": "section_markdown cannot be empty"}, status=400)
        if not instruction:
            return Response({"error": "instruction cannot be empty"}, status=400)

        version = request.data.get('version')
        if version not in (None, ''):
            try:
                int(version)
            except (TypeError, ValueError):
                return Response({"error": "version must be a number"}, status=400)

        raw_document_ids = request.data.get('document_ids') or []
        if isinstance(raw_document_ids, str):
            document_ids = [raw_document_ids]
        elif isinstance(raw_document_ids, list):
            document_ids = [str(did) for did in raw_document_ids if did]
        else:
            document_ids = []

        try:
            import hashlib
            from django.core import signing
            from deals.services.analysis_section_rewrite import AnalysisSectionRewriteService

            rewrite_service = AnalysisSectionRewriteService()
            confirmation_token = request.data.get("confirmation_token")
            if confirmation_token:
                try:
                    confirmation = signing.loads(
                        confirmation_token,
                        salt="analysis-section-rewrite",
                        max_age=3600,
                    )
                except signing.BadSignature:
                    return Response(
                        {"error": "The rewrite confirmation is invalid or expired."},
                        status=status.HTTP_400_BAD_REQUEST,
                    )
                expected = {
                    "deal_id": str(deal.id),
                    "version": str(version or ""),
                    "section_title": section_title,
                    "report_sha256": hashlib.sha256(full_report.encode("utf-8")).hexdigest(),
                }
                if any(confirmation.get(key) != value for key, value in expected.items()):
                    return Response(
                        {"error": "The report or section changed after the preview. Generate a new rewrite preview."},
                        status=status.HTTP_409_CONFLICT,
                    )
                if confirmation.get("selection_patch"):
                    return Response({"error": "Save selection previews through update_analysis_report."}, status=400)
                rewritten = str(confirmation.get("section_markdown") or "").strip()
                updated_report = rewrite_service.replace_section(full_report, section_title, rewritten)
                rewrite_service.persist(deal=deal, full_report=updated_report, version=version, actor=request.user)
                if confirmation.get('audit_log_id'):
                    applied_audit = AIAuditLog.objects.filter(pk=confirmation['audit_log_id'],
                        source_type='analysis_section_rewrite', source_id=str(deal.id)).first()
                    if applied_audit:
                        metadata = applied_audit.source_metadata or {}
                        applied_audit.source_metadata = {**metadata, 'report_section_outcome':
                            'saved_with_gaps' if metadata.get('report_validation_warnings') else 'accepted'}
                        applied_audit.completed_at = timezone.now()
                        applied_audit.save(update_fields=['source_metadata', 'completed_at'])
                return Response({
                    "section_markdown": rewritten,
                    "full_report": updated_report,
                    "persisted": True,
                    "confirmation_required": False,
                })

            from ai_orchestrator.services.bulk_prompt_contracts import IC_REPORT_SECTION_STAGE_KEYS
            from ai_orchestrator.services.pipeline_registry import PipelineRegistryService
            from .tasks import rewrite_analysis_section_async

            selected_text = request.data.get("selected_text")
            if rewrite_scope == "selection":
                if not isinstance(selected_text, str) or not selected_text.strip() or len(selected_text) > 8000:
                    return Response({"error": "Select up to 8,000 characters to rewrite."}, status=400)
                try:
                    analysis, full_report = rewrite_service.selection_report(deal, version)
                    version = analysis.version if analysis else None
                    section_markdown, _, _ = rewrite_service.locate_section(full_report, section_title)
                    rewrite_service.selection_offset(section_markdown, selected_text)
                except ValueError as exc:
                    return Response({"error": str(exc)}, status=400)

            known_title = rewrite_service.published_section_title(section_title)
            pipeline_key = "ic_report_generation" if known_title else "analysis_support"
            stage_key = IC_REPORT_SECTION_STAGE_KEYS[known_title] if known_title else "section_rewrite"
            if known_title:
                from ai_orchestrator.services.report_sections import ICReportSectionService

                stage = ICReportSectionService._resolve_prompt_stage(known_title)
            else:
                stage = PipelineRegistryService.resolve_stage(pipeline_key, stage_key)
            task_id = str(uuid.uuid4())
            audit = AIRuntimeService.create_audit_log(
                source_type="analysis_section_rewrite",
                source_id=str(deal.id),
                context_label=f"IC section rewrite: {deal.title} / {section_title}",
                requested_by=request.user,
                celery_task_id=task_id,
                pipeline=stage.pipeline,
                pipeline_stage=stage.stage,
                prompt_revision=stage.prompt_revision,
                status="PENDING",
                source_metadata={
                    "deal_id": str(deal.id),
                    "section_title": section_title,
                    "analysis_version": version,
                    "rewrite": True,
                    "rewrite_scope": rewrite_scope,
                },
            )
            try:
                rewrite_analysis_section_async.apply_async(
                    kwargs={
                        "deal_id": str(deal.id),
                        "section_title": section_title,
                        "section_markdown": section_markdown,
                        "instruction": instruction,
                        "full_report": full_report,
                        "version": version,
                        "document_ids": document_ids,
                        "audit_log_id": str(audit.id),
                        "use_review_feedback": bool(request.data.get('use_review_feedback', True)),
                        "rewrite_scope": rewrite_scope,
                        **({"selected_text": selected_text} if rewrite_scope == "selection" else {}),
                    },
                    queue="high_priority", task_id=task_id,
                )
            except Exception as exc:
                audit.status = "FAILED"
                audit.is_success = False
                audit.error_message = str(exc)[:2000]
                audit.completed_at = timezone.now()
                audit.save(update_fields=["status", "is_success", "error_message", "completed_at"])
                raise
            return Response({
                "status": "queued",
                "task_id": task_id,
                "audit_log_id": str(audit.id),
                "section_title": section_title,
                "persisted": False,
            }, status=status.HTTP_202_ACCEPTED)
        except Exception as exc:
            logger.exception("Failed to rewrite analysis section for deal %s", deal.id)
            return Response({"error": str(exc)}, status=500)

    @action(detail=True, methods=['get'], url_path=r'rewrite_analysis_section_status/(?P<task_id>[^/.]+)')
    def rewrite_analysis_section_status(self, request, pk=None, task_id=None):
        """Return only a rewrite preview queued for this deal."""
        from celery.result import AsyncResult

        deal = self.get_object()
        audit = AIAuditLog.objects.filter(
            source_type="analysis_section_rewrite",
            source_id=str(deal.id),
            celery_task_id=task_id,
        ).first()
        if not audit:
            return Response({"error": "Section rewrite task not found."}, status=status.HTTP_404_NOT_FOUND)
        result = AsyncResult(task_id)
        if result.status == "SUCCESS" or audit.status == "COMPLETED":
            preview = audit.parsed_json if isinstance(audit.parsed_json, dict) else {}
            if not preview.get("section_markdown"):
                return Response({
                    "status": "FAILURE", "audit_log_id": str(audit.id),
                    "error": "The rewrite finished without a saved preview.",
                })
            return Response({"status": "SUCCESS", "audit_log_id": str(audit.id), **preview})
        if result.status == "FAILURE" or audit.status == "FAILED":
            return Response({
                "status": "FAILURE", "audit_log_id": str(audit.id),
                "error": audit.error_message or "Section rewrite failed.",
            })
        return Response({
            "status": result.status,
            "audit_log_id": str(audit.id),
            "message": "Section rewrite is running." if audit.status == "PROCESSING" else "Section rewrite is queued.",
        })
    
    def create(self, request, *args, **kwargs):
        """
        Custom create to support session-based deal initialization (from OneDrive or Email).
        """
        session_id = request.data.get('sessionId')
        if not session_id:
            return super().create(request, *args, **kwargs)

        try:
            from ai_orchestrator.models import AIAuditLog
            from .services.folder_analysis import FolderAnalysisService

            # 1. Resolve Session/Audit Log
            audit_log = AIAuditLog.objects.filter(id=session_id).first()
            if not audit_log:
                return Response({"error": "Invalid session or audit log ID"}, status=400)

            # 2. Validate before opening the atomic persistence boundary.
            serializer = self.get_serializer(data=request.data)
            serializer.is_valid(raise_exception=True)

            with transaction.atomic():
                deal = serializer.save()
                result = FolderAnalysisService.confirm_deal_from_session(session_id, deal)

                if result.get("error"):
                    transaction.set_rollback(True)
                    return Response(result, status=400)

                confirmed_deal_id = result.get("deal_id")
                if confirmed_deal_id and str(confirmed_deal_id) != str(deal.id):
                    deal = Deal.objects.get(id=confirmed_deal_id)

                if audit_log.source_type == 'email' and audit_log.source_id:
                    from microsoft.models import Email

                    source_email = Email.objects.select_for_update().filter(id=audit_log.source_id).first()
                    if not source_email:
                        raise ValueError(f"Source email {audit_log.source_id} does not exist")
                    thread = Email.objects.filter(id=source_email.id)
                    if source_email.conversation_id:
                        thread = Email.objects.filter(conversation_id=source_email.conversation_id)
                    thread.update(deal=deal)
                    source_email.is_processed = True
                    source_email.save(update_fields=["is_processed"])

            # 5. Return the finalized deal
            return Response(self.get_serializer(deal).data, status=status.HTTP_201_CREATED)

        except Exception as e:
            import traceback
            logger.error(f"Failed to confirm deal from session {session_id}: {traceback.format_exc()}")
            return Response({"error": str(e)}, status=500)

    def perform_create(self, serializer):
        deal = serializer.save()
        DealCreationService.process_deal_creation(deal, serializer.validated_data, self.request.user)

    @action(detail=True, methods=['patch', 'post'])
    def connect_onedrive(self, request, pk=None):
        """
        Manually link (or relink) a OneDrive folder to an existing deal.
        """
        from microsoft.services.graph_service import DMS_USER_EMAIL

        deal = self.get_object()
        folder_id = request.data.get('source_onedrive_id')
        drive_id = request.data.get('source_drive_id')
        
        if not folder_id or not drive_id:
            return Response({"error": "source_onedrive_id and source_drive_id are required"}, status=400)

        # If relinking to a different folder, clean up documents from the old folder
        if deal.source_onedrive_id and deal.source_onedrive_id != folder_id:
            old_docs = deal.documents.filter(Q(onedrive_id__isnull=False) & ~Q(onedrive_id=''))
            old_doc_ids = [str(d.id) for d in old_docs]
            if old_doc_ids:
                from ai_orchestrator.models import DocumentChunk
                DocumentChunk.objects.filter(source_type='document', source_id__in=old_doc_ids).delete()
                old_docs.delete()
            
        deal.source_onedrive_id = folder_id
        deal.source_drive_id = drive_id
        deal.folder_not_available = False
        deal.folder_file_count = None
        deal.folder_readable_file_count = None
        deal.folder_last_scanned_at = None
        deal.save(update_fields=[
            'source_onedrive_id', 'source_drive_id', 'folder_not_available',
            'folder_file_count', 'folder_readable_file_count', 'folder_last_scanned_at',
        ])

        user_email = DMS_USER_EMAIL
        from deals.tasks import prepare_linked_folder_vdr_async

        task = prepare_linked_folder_vdr_async.apply_async(
            kwargs={
                "deal_id": str(deal.id),
                "folder_id": folder_id,
                "drive_id": drive_id,
                "user_email": user_email,
            },
            queue="folder_scan",
        )
        deal.processing_status = "processing"
        deal.processing_error = None
        deal.save(update_fields=["processing_status", "processing_error"])

        return Response({
            "status": "queued",
            "message": "Folder linked. Complete VDR artifact processing is queued; report generation will wait for confirmation.",
            "source_onedrive_id": deal.source_onedrive_id,
            "source_drive_id": deal.source_drive_id,
            "task_id": task.id,
        })

    @action(detail=True, methods=['post'], url_path='mark-no-folder')
    def mark_no_folder(self, request, pk=None):
        """Resolve a missing-folder exception without deleting any deal data."""
        deal = self.get_object()
        if deal.source_onedrive_id or deal.source_drive_id:
            return Response(
                {"error": "Unlink the connected OneDrive folder before marking this deal as having no folder."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        deal.folder_not_available = True
        deal.save(update_fields=['folder_not_available'])
        return Response({
            "status": "completed",
            "message": "Deal marked as having no OneDrive folder.",
        })

    @action(detail=True, methods=['post', 'delete'], url_path='unlink_onedrive')
    def unlink_onedrive(self, request, pk=None):
        """
        Unlink the connected OneDrive folder from the deal and reset processing state.
        Removes imported OneDrive documents so a clean folder can be connected.
        """
        deal = self.get_object()

        # 1. Revoke any active VDR indexing tasks
        from ai_orchestrator.models import AIAuditLog
        from config.celery import app as celery_app
        onedrive_docs = DealDocument.objects.filter(deal=deal).filter(
            Q(onedrive_id__isnull=False) & ~Q(onedrive_id='')
        )
        doc_ids = [str(document.id) for document in onedrive_docs]
        running_logs = AIAuditLog.objects.filter(
            source_type='vdr_indexing',
            source_id=str(deal.id),
            status__in=['PENDING', 'PROCESSING'],
        )
        for log in running_logs:
            meta = log.source_metadata or {}
            task_ids = [
                log.celery_task_id,
                meta.get('callback_task_id'),
                *(meta.get('child_task_ids') or []),
            ]
            for tid in filter(None, task_ids):
                try:
                    celery_app.control.revoke(tid, terminate=True, signal='SIGKILL')
                except Exception:
                    pass
            log.status = 'FAILED'
            log.is_success = False
            log.error_message = 'VDR cancelled due to folder unlinking.'
            log.completed_at = timezone.now()
            log.source_metadata = {
                **meta,
                'cancel_requested': True,
                'cancel_requested_at': timezone.now().isoformat(),
                'cancel_reason': 'folder_unlinked',
            }
            log.save(update_fields=[
                'status', 'is_success', 'error_message', 'completed_at', 'source_metadata',
            ])

        if doc_ids:
            AIAuditLog.objects.filter(
                source_type='document_evidence_segment',
                source_id__in=doc_ids,
                status__in=['PENDING', 'PROCESSING'],
            ).update(
                status='FAILED',
                is_success=False,
                error_message='Cancelled because the linked VDR folder was removed.',
                completed_at=timezone.now(),
            )

        # 2. Clean up DealDocument records originating from this OneDrive folder
        from ai_orchestrator.models import DocumentChunk
        if doc_ids:
            DocumentChunk.objects.filter(source_type='document', source_id__in=doc_ids).delete()
            onedrive_docs.delete()

        # 3. Reset deal fields
        deal.source_onedrive_id = None
        deal.source_drive_id = None
        deal.folder_not_available = False
        deal.folder_file_count = None
        deal.folder_readable_file_count = None
        deal.folder_last_scanned_at = None
        deal.processing_status = 'idle'
        deal.processing_error = None
        deal.save(update_fields=[
            'source_onedrive_id', 'source_drive_id', 'folder_not_available',
            'folder_file_count', 'folder_readable_file_count', 'folder_last_scanned_at',
            'processing_status', 'processing_error',
        ])

        return Response({
            'status': 'unlinked',
            'message': 'OneDrive folder unlinked successfully. Deal documents reset.',
            'deal_id': str(deal.id),
        })

    @extend_schema(
        summary="Get deals grouped by priority",
        description="Retrieve all deals grouped by their priority level.",
        tags=["Deals"],
        responses={200: DealListSerializer(many=True)},
    )
    @action(detail=False, methods=['get'])
    def by_priority(self, request):
        # Group deals by priority level for dashboard/analytics views
        try:
            deals = self.get_queryset()
            grouped = {}
            # Iterate through all possible priority choices to ensure all groups are present
            for priority, _ in Deal._meta.get_field('priority').choices:
                grouped[priority] = DealListSerializer(
                    deals.filter(priority=priority),
                    many=True
                ).data
            return Response(grouped, status=status.HTTP_200_OK)
        except Exception as e:
            logger.error(f"Error in by_priority: {str(e)}")
            return Response(
                {
                    'error': 'Failed to group deals by priority',
                    'details': str(e)
                },
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )

    @action(detail=True, methods=['get'])
    def get_paginated_extracted_text(self, request, pk=None):
        """
        Returns a slice of the extracted_text to avoid sending massive payloads.
        Query params: offset (int), limit (int, default 50000)
        """
        deal = self.get_object()
        offset = int(request.query_params.get('offset', 0))
        limit = int(request.query_params.get('limit', 50000))
        
        full_text = deal.extracted_text or ""
        total_length = len(full_text)
        
        text_slice = full_text[offset : offset + limit]
        
        return Response({
            "text": text_slice,
            "next_offset": offset + limit if offset + limit < total_length else None,
            "total_length": total_length
        })

    @action(detail=False, methods=['post'])
    def analyze_folder(self, request):
        """
        Kicks off an asynchronous folder analysis. Returns a task_id.
        """
        folder_id = request.data.get('folder_id')
        folder_name = request.data.get('folder_name', folder_id)
        drive_id = request.data.get('drive_id')
        
        if not folder_id:
            return Response({"error": "folder_id is required"}, status=400)
            
        result = FolderAnalysisService.queue_folder_analysis(folder_id, folder_name, drive_id)
        return Response(result)

    @action(detail=False, methods=['post'])
    def analyze_selection(self, request):
        """
        Kicks off AI extraction based on specific user-selected file IDs.
        """
        session_id = request.data.get('session_id')
        selected_file_ids = request.data.get('selected_file_ids', [])
        
        if not session_id or not selected_file_ids:
            return Response({"error": "session_id and selected_file_ids are required"}, status=400)
            
        try:
            result = FolderAnalysisService.trigger_selection_analysis(session_id, selected_file_ids)
            if "error" in result:
                return Response(result, status=400)
            return Response(result)
        except Exception as e:
            logger.error(f"Analyze selection failed: {str(e)}")
            return Response({"error": str(e)}, status=500)

    @action(detail=False, methods=['get'], url_path='task-status/(?P<task_id>[^/.]+)')
    def task_status(self, request, task_id=None):
        """
        Polls the status of an AI analysis task.
        """
        result = FolderAnalysisService.get_task_status(task_id)
        if result.get("status") == "FAILURE" or "error" in result:
            return Response(result, status=500)
        return Response(result)

    @action(detail=False, methods=['post'])
    def create_from_audit_log(self, request):
        """
        Kicks off the confirmation step for an existing audit log.
        Re-caches the session data so it can be confirmed via standard confirm_folder_deal.
        """
        log_id = request.data.get('audit_log_id')
        if not log_id:
            return Response({"error": "audit_log_id is required"}, status=400)
        
        result = FolderAnalysisService.create_session_from_audit_log(log_id)
        if "error" in result:
            return Response(result, status=400)
        return Response(result)

    @action(detail=False, methods=['post'])
    def confirm_selection_analysis(self, request):
        """
        Runs the final Qwen analysis on the approved subset of preflight-passed files.
        """
        session_id = request.data.get('session_id')
        selected_file_ids = request.data.get('selected_file_ids', [])

        if not session_id or not selected_file_ids:
            return Response({"error": "session_id and selected_file_ids are required"}, status=400)

        result = FolderAnalysisService.confirm_selection_analysis(session_id, selected_file_ids)
        if "error" in result:
            return Response(result, status=400)
        return Response(result)

    @action(detail=False, methods=['post'])
    def confirm_folder_deal(self, request):
        """
        Creates the Deal from the preliminary analysis.
        """
        session_id = request.data.get('session_id')
        deal_data = request.data.get('deal_data', {})
        
        if not session_id or not deal_data:
            return Response({"error": "session_id and deal_data are required"}, status=400)
            
        # 1. Create the Deal
        serializer = self.get_serializer(data=deal_data)
        if serializer.is_valid():
            deal = serializer.save()
            result = FolderAnalysisService.confirm_deal_from_session(session_id, deal)
            if "error" in result:
                deal.delete()
                return Response(result, status=400)
            status_code = 200 if result.get("message") == "Deal already created from this analysis session." else 201
            return Response(result, status=status_code)
            
        return Response(serializer.errors, status=400)

    @action(detail=True, methods=['post'])
    def start_vdr_processing(self, request, pk=None):
        """
        Starts deferred VDR processing for a deal linked to a OneDrive folder.
        """
        deal = self.get_object()
        result = FolderAnalysisService.trigger_vdr_processing(deal)
        if "error" in result:
            return Response(result, status=400)
        return Response(result)

    @action(detail=True, methods=['post'], url_path='fresh-vdr-processing')
    def fresh_vdr_processing(self, request, pk=None):
        """Run the complete VDR pipeline without reusing cached artifacts."""
        deal = self.get_object()
        result = FolderAnalysisService.trigger_vdr_processing(deal, force_fresh=True)
        if "error" in result:
            return Response(result, status=400)
        return Response(result, status=status.HTTP_202_ACCEPTED)

    @action(detail=True, methods=['post'], url_path='resume-vdr-processing')
    def resume_vdr_processing(self, request, pk=None):
        """Resume failed VDR processing using cached document segments."""
        deal = self.get_object()
        result = FolderAnalysisService.resume_vdr_processing(deal)
        if "error" in result:
            return Response(result, status=400)
        return Response(result, status=status.HTTP_202_ACCEPTED)

    @action(detail=True, methods=['post'], url_path='redo-deal-synthesis')
    def redo_deal_synthesis(self, request, pk=None):
        """Refresh AI-owned deal and financial fields from indexed evidence only."""
        deal = self.get_object()
        with transaction.atomic():
            locked_deal = Deal.objects.select_for_update().get(pk=deal.pk)
            if locked_deal.processing_status == "processing":
                return Response(
                    {"error": "VDR processing is still running for this deal."},
                    status=status.HTTP_409_CONFLICT,
                )
            active = AIAuditLog.objects.filter(
                source_type="deal_synthesis",
                source_id=str(deal.id),
                status__in=["PENDING", "PROCESSING"],
            ).order_by("-created_at").first()
            if active:
                return Response({
                    "status": "queued" if active.status == "PENDING" else "processing",
                    "task_id": active.celery_task_id,
                    "audit_log_id": str(active.id),
                    "reused": True,
                    "message": "Deal synthesis is already running.",
                }, status=status.HTTP_202_ACCEPTED)
            financial_fill = AIAuditLog.objects.filter(
                source_type="internal_financial_profile_fill",
                source_id=str(deal.id),
                status__in=["PENDING", "PROCESSING"],
            ).exists()
            if financial_fill:
                return Response(
                    {"error": "Financial extraction is already running for this deal."},
                    status=status.HTTP_409_CONFLICT,
                )

            document_ids = list(
                deal.documents.filter(is_indexed=True).values_list("id", flat=True)
            )
            if not document_ids:
                return Response(
                    {"error": "No indexed documents are available for deal synthesis."},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            audit = AIRuntimeService.create_audit_log(
                source_type="deal_synthesis",
                source_id=str(deal.id),
                context_label=f"Redo deal synthesis: {deal.title}",
                requested_by=request.user,
                status="PENDING",
                is_success=False,
                system_prompt="Refresh AI-owned deal fields and financial data from indexed evidence.",
                user_prompt=f"Redo deal synthesis for {deal.title} without reprocessing documents.",
                source_metadata={
                    "deal_id": str(deal.id),
                    "deal_title": deal.title,
                    "queue_kind": "deal_synthesis",
                    "queue_state": "queued",
                    "workflow_stage": "queued",
                    "indexed_document_count": len(document_ids),
                    "required_document_ids": [str(value) for value in document_ids],
                    "write_policy": "refresh_ai_owned_only",
                    "reprocess_documents": False,
                    "regenerate_report": False,
                    "result_route": (
                        f"/deals/{deal.id}?tab=key-financials"
                        "#venture-intelligence-section"
                    ),
                },
            )

        from .tasks import redo_deal_synthesis_task

        try:
            task = redo_deal_synthesis_task.apply_async(
                kwargs={"deal_id": str(deal.id), "audit_log_id": str(audit.id)},
                queue="high_priority",
            )
        except Exception as exc:
            audit.status = "FAILED"
            audit.is_success = False
            audit.error_message = str(exc)
            audit.completed_at = timezone.now()
            audit.source_metadata = {
                **(audit.source_metadata or {}),
                "queue_state": "failed",
                "workflow_stage": "queue_failed",
            }
            audit.save(update_fields=[
                "status", "is_success", "error_message", "completed_at", "source_metadata",
            ])
            raise
        audit.celery_task_id = task.id
        audit.save(update_fields=["celery_task_id"])
        return Response({
            "status": "queued",
            "task_id": task.id,
            "audit_log_id": str(audit.id),
            "reused": False,
            "message": "Deal synthesis queued from existing indexed evidence.",
        }, status=status.HTTP_202_ACCEPTED)

    @action(detail=True, methods=['post'], url_path='rerun-vdr-documents')
    def rerun_vdr_documents(self, request, pk=None):
        """Rerun selected linked documents through the full VDR pipeline."""
        deal = self.get_object()
        document_ids = request.data.get("document_ids", [])
        if not isinstance(document_ids, list):
            return Response({"error": "document_ids must be a list."}, status=400)

        result = FolderAnalysisService.rerun_vdr_documents(deal, document_ids)
        if "error" in result:
            return Response(result, status=400)
        return Response(result, status=status.HTTP_202_ACCEPTED)

    @action(detail=True, methods=['post'], url_path='rescan_folder')
    def rescan_folder(self, request, pk=None):
        """Refresh the persisted OneDrive file tree without starting VDR processing."""
        deal = self.get_object()
        if not deal.source_onedrive_id or not deal.source_drive_id:
            return Response(
                {"error": "This deal is not linked to a OneDrive folder."},
                status=400,
            )

        from microsoft.services.graph_service import DMS_USER_EMAIL

        try:
            file_count = FolderAnalysisService.persist_folder_tree(
                deal=deal,
                folder_id=deal.source_onedrive_id,
                drive_id=deal.source_drive_id,
                user_email=DMS_USER_EMAIL,
            )
        except Exception as exc:
            logger.exception("Folder rescan failed for deal %s", deal.id)
            return Response(
                {"error": f"Folder scan failed: {exc}"},
                status=502,
            )

        return Response({
            "status": "completed",
            "file_count": file_count,
            "message": f"Folder scan complete. Found {file_count} files.",
        })

    @action(detail=True, methods=['get'], url_path='vdr-status')
    def vdr_status(self, request, pk=None):
        """Return the live VDR segment, lease owner, and inference slot state."""
        deal = self.get_object()
        parent = AIAuditLog.objects.filter(
            source_type__in=['vdr_indexing', 'deal_full_synthesis'],
            source_id=str(deal.id),
            status__in=['PENDING', 'PROCESSING'],
        ).order_by('-created_at').first()
        parent_metadata = (parent.source_metadata or {}) if parent else {}

        active_segment = None
        queued_segments = 0
        if parent:
            segments = list(AIAuditLog.objects.filter(
                source_metadata__vdr_parent_audit_id=str(parent.id),
                status__in=['PENDING', 'PROCESSING'],
            ).order_by('created_at'))
            active_segment_model = next(
                (segment for segment in segments
                 if (segment.source_metadata or {}).get('inference_state') == 'active'),
                None,
            )
            active_segment_model = active_segment_model or next(
                (segment for segment in segments
                 if (segment.source_metadata or {}).get('inference_state') == 'queued'),
                None,
            )
            queued_segments = sum(
                1 for segment in segments
                if (segment.source_metadata or {}).get('inference_state') == 'queued'
            )
            if active_segment_model:
                metadata = active_segment_model.source_metadata or {}
                active_segment = {
                    'audit_log_id': str(active_segment_model.id),
                    'celery_task_id': active_segment_model.celery_task_id,
                    'context_label': active_segment_model.context_label,
                    'status': active_segment_model.status,
                    'inference_state': metadata.get('inference_state'),
                    'inference_started_at': metadata.get('inference_started_at'),
                    'inference_queue_entered_at': metadata.get('inference_queue_entered_at'),
                    'inference_queue_wait_ms': metadata.get('inference_queue_wait_ms'),
                    'segment_index': (metadata.get('segment_index') or 0) + 1,
                    'segment_count': metadata.get('segment_count'),
                }

        lease_owner = cache.get('ai:inference:lease:v1')
        if not isinstance(lease_owner, dict):
            lease_owner = None

        slots = []
        slot_warning = None
        if getattr(settings, 'AI_SLOT_TRANSPORT_ENABLED', True):
            try:
                parsed = urlsplit(getattr(settings, 'VLLM_BASE_URL', ''))
                slot_url = f'{parsed.scheme}://{parsed.netloc}/slots'
                api_key = getattr(settings, 'VLLM_API_KEY', '')
                headers = {'Authorization': f'Bearer {api_key}'} if api_key else {}
                slot_response = requests.get(slot_url, headers=headers, timeout=3)
                slot_response.raise_for_status()
                payload = slot_response.json()
                slots = [
                    {
                        key: slot.get(key)
                        for key in ('id', 'id_task', 'is_processing', 'n_prompt_tokens', 'n_decoded', 'n_remain')
                    }
                    for slot in payload if isinstance(payload, list) and isinstance(slot, dict)
                ]
            except Exception as exc:
                slot_warning = str(exc)

        return Response({
            'deal_id': str(deal.id),
            'deal_status': deal.processing_status,
            'parent': {
                'audit_log_id': str(parent.id) if parent else None,
                'celery_task_id': parent.celery_task_id if parent else None,
                'status': parent.status if parent else None,
                'created_at': parent.created_at if parent else None,
                'job_kind': parent_metadata.get('queue_kind') if parent else None,
                'queue_state': parent_metadata.get('queue_state') if parent else None,
                'queue_position': (
                    __import__('deals.services.vdr_queue', fromlist=['queue_position']).queue_position(str(parent.id))
                    if parent and parent_metadata.get('queue_version') == 2 else None
                ),
                'current_unit_type': parent_metadata.get('current_unit_type') if parent else None,
                'current_unit_key': parent_metadata.get('current_unit_key') if parent else None,
                'heartbeat_at': parent_metadata.get('heartbeat_at') if parent else None,
                'recovery_count': parent_metadata.get('recovery_count', 0) if parent else 0,
                'max_recoveries': parent_metadata.get('max_recoveries', 3) if parent else 3,
                'document_queue': parent_metadata.get('document_queue', []) if parent else [],
                'report_section_queue': parent_metadata.get('report_section_queue', []) if parent else [],
            },
            'active_segment': active_segment,
            'queued_segment_count': queued_segments,
            'lease_owner': lease_owner,
            'lease_matches_active_segment': bool(
                active_segment and lease_owner
                and lease_owner.get('audit_log_id') == active_segment['audit_log_id']
            ),
            'slots': slots,
            'slot_warning': slot_warning,
        })

    @action(detail=True, methods=['post'])
    def confirm_vdr_analysis(self, request, pk=None):
        """Backward-compatible report action using the common deal evidence set."""
        deal = self.get_object()
        result = FolderAnalysisService.trigger_vdr_analysis(
            deal, allow_gaps=bool(request.data.get('allow_gaps', False)),
            force_regenerate=bool(request.data.get('force_regenerate', False)),
            use_review_feedback=bool(request.data.get('use_review_feedback', True)),
        )
        if "error" in result:
            return Response(result, status=400)
        return Response(result)

    @action(detail=True, methods=['get'], url_path='analysis-readiness')
    def analysis_readiness(self, request, pk=None):
        return Response(FolderAnalysisService.deal_analysis_readiness(self.get_object()))

    @action(detail=True, methods=['post'], url_path='build-analysis-report')
    def build_analysis_report(self, request, pk=None):
        deal = self.get_object()
        result = FolderAnalysisService.trigger_vdr_analysis(
            deal, allow_gaps=bool(request.data.get('allow_gaps', False)),
            force_regenerate=bool(request.data.get('force_regenerate', False)),
            use_review_feedback=bool(request.data.get('use_review_feedback', True)),
        )
        if 'error' in result:
            return Response(result, status=status.HTTP_409_CONFLICT)
        return Response(result, status=status.HTTP_202_ACCEPTED)

    @action(detail=True, methods=['post'])
    def analyze_additional_documents(self, request, pk=None):
        """
        Updates the AI Summary (V2 Analysis) using the existing analysis and newly selected documents.
        Enforces a maximum of 5 documents at once.
        """
        deal = self.get_object()
        document_ids = request.data.get('document_ids', [])
        
        if not document_ids:
            return Response({"error": "No document IDs provided"}, status=400)
            
        if len(document_ids) > 5:
            return Response({"error": "Neural limit exceeded: Maximum 5 documents can be analyzed per incremental batch."}, status=400)
            
        docs = deal.documents.filter(id__in=document_ids)
        if not docs.exists():
            return Response({"error": "No matching documents found for this deal"}, status=400)
            
        from .tasks import analyze_additional_documents_async
        from ai_orchestrator.models import AIAuditLog, AIPersonality, AISkill
        
        # 1. Create a PENDING audit log immediately for visibility and cancellation support
        personality = AIPersonality.objects.filter(is_default=True).first()
        skill = AISkill.objects.filter(name='vdr_incremental_analysis').first()
        if not skill:
            return Response({"error": "AI skill 'vdr_incremental_analysis' is not configured."}, status=500)
        
        audit_log = AIRuntimeService.create_audit_log(
            source_type='vdr_incremental_analysis',
            source_id=str(deal.id),
            context_label=f"Incremental Analysis: {deal.title}",
            personality=personality,
            skill=skill,
            status='PENDING',
            is_success=False,
            system_prompt="Queued for incremental forensic analysis...",
            user_prompt=f"Analyzing {docs.count()} new documents for Deal: {deal.title}",
        )

        # 2. Trigger async task
        task = analyze_additional_documents_async.apply_async(
            kwargs={
                'deal_id': str(deal.id),
                'document_ids': document_ids,
                'audit_log_id': str(audit_log.id)
            },
            queue='high_priority'
        )
        
        audit_log.celery_task_id = task.id
        audit_log.save()
        
        return Response({
            "task_id": task.id,
            "audit_log_id": str(audit_log.id),
            "status": "queued",
            "message": f"Incremental analysis queued for {docs.count()} documents."
        })

    @action(detail=True, methods=['post'])
    def upload_document(self, request, pk=None):
        """
        Manually upload a file to the deal's VDR.
        """
        deal = self.get_object()
        file_obj = request.FILES.get('file')
        
        if not file_obj:
            return Response({"error": "No file provided"}, status=400)

        if file_obj.size > 25 * 1024 * 1024:
            return Response({"error": "Document must be 25 MB or smaller."}, status=400)

        extension = os.path.splitext(os.path.basename(file_obj.name or ""))[1].lower()
        if extension not in DocumentProcessorService.SUPPORTED_EXTENSIONS:
            return Response({"error": f"Unsupported file type: {extension or 'unknown'}"}, status=400)

        try:
            from django.utils import timezone
            from .tasks import process_manual_document
            doc_processor = DocumentProcessorService()
            file_content = file_obj.read()
            file_name = os.path.basename(file_obj.name)
            
            from .models import DocumentType
            doc_type = DocumentType.OTHER
            name_lower = file_name.lower()
            if any(k in name_lower for k in ['financial', 'mis', 'model', 'projection']): 
                doc_type = DocumentType.FINANCIALS
            elif any(k in name_lower for k in ['legal', 'sha', 'ssa', 'term sheet']): 
                doc_type = DocumentType.LEGAL
            elif any(k in name_lower for k in ['teaser', 'deck', 'pitch', 'im']): 
                doc_type = DocumentType.PITCH_DECK
            elif any(k in name_lower for k in ['annual report', 'industry report', 'market report', 'sector report']):
                doc_type = DocumentType.MEMO
                
            try:
                extraction = doc_processor.get_evidence_extraction_result(file_content, file_name)
            except Exception as exc:
                return Response({"error": f"Could not read this document: {exc}"}, status=422)
            extracted_text = (extraction.get("raw_extracted_text") or extraction.get("text") or "").strip()
            normalized_text = (extraction.get("normalized_text") or extraction.get("text") or extracted_text).strip()
            
            from .models import DealDocument
            with transaction.atomic():
                doc = DealDocument.objects.create(
                deal=deal,
                title=file_name,
                document_type=doc_type,
                extracted_text=extracted_text,
                normalized_text=normalized_text,
                extraction_manifest=extraction.get("structured_data") or {},
                is_indexed=False,
                is_ai_analyzed=False,
                extraction_mode=extraction.get("mode"),
                transcription_status=extraction["transcription_status"],
                evidence_json={
                    "upload_processing_status": "queued",
                    "quality_flags": extraction.get("quality_flags", []),
                    "source_metadata": {
                        "filename": file_name,
                        "size": file_obj.size,
                        "extraction": extraction.get("mode") or "unknown",
                    },
                },
                chunking_status="not_chunked",
                last_transcribed_at=timezone.now() if normalized_text else None,
                uploaded_by=request.user.profile if hasattr(request.user, 'profile') else None
                )
                transaction.on_commit(lambda: process_manual_document.delay(str(doc.id)))

            from .serializers import DealDocumentSerializer
            return Response({
                "status": "queued",
                "message": "Document text saved. Evidence extraction is queued.",
                "document": DealDocumentSerializer(doc).data
            }, status=202)
            
        except Exception as e:
            import logging
            logger = logging.getLogger(__name__)
            logger.error(f"Manual upload failed: {str(e)}")
            return Response({"error": str(e)}, status=500)

    @action(detail=True, methods=['post'])
    def fetch_competitors(self, request, pk=None):
        """
        Triggers an asynchronous background Celery task to research and fetch competitors.
        """
        deal = self.get_object()
        instruction = str(request.data.get("instruction") or "").strip()[:1000]
        # Competitor candidates are server-owned state. Never merge arbitrary
        # candidate objects supplied by a browser into the deal record.
        existing_competitors = []

        if request.data.get("sync") and not settings.DEBUG:
            return Response(
                {"error": "Synchronous competitor research is disabled outside development."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        if request.data.get("sync"):
            try:
                from .tasks import fetch_competitors_async_task
                result = fetch_competitors_async_task(
                    str(deal.id),
                    instruction=instruction,
                    existing_competitors=existing_competitors,
                )
                if result.get("error"):
                    return Response({"status": "FAILURE", "error": result["error"]}, status=400)
                from .services.competitor_intelligence import annotate_existing_competitors
                competitors = annotate_existing_competitors(deal, result.get("competitors", []))
                if not competitors:
                    return Response({
                        "status": "FAILURE",
                        "error": result.get("message", "Live web search returned no grounded competitors."),
                        "response": result.get("response", ""),
                        "competitors": [],
                        "diagnostics": result.get("diagnostics", {}),
                    })
                return Response({
                    "status": "SUCCESS",
                    "response": result.get("response", ""),
                    "competitors": competitors,
                    "message": result.get("message", "Competitor research completed."),
                    "diagnostics": result.get("diagnostics", {}),
                })
            except Exception as e:
                logger.error(f"Failed to run synchronous competitors search for deal {deal.id}: {str(e)}", exc_info=True)
                return Response({"error": f"Failed to run competitors research: {str(e)}"}, status=500)

        try:
            from celery.result import AsyncResult
            from celery.states import READY_STATES
            from .tasks import fetch_competitors_async_task

            cache_key = _competitor_research_cache_key(deal.id)
            existing_task_id = cache.get(cache_key)
            if existing_task_id:
                existing_status = AsyncResult(existing_task_id).status
                if existing_status not in READY_STATES:
                    return Response({
                        "status": "queued",
                        "task_id": existing_task_id,
                        "reused": True,
                        "message": "Competitor research is already running. Reusing the active task.",
                    })
                cache.delete(cache_key)

            task_id = str(uuid.uuid4())
            claimed = cache.add(
                cache_key,
                task_id,
                timeout=COMPETITOR_RESEARCH_LOCK_SECONDS,
            )
            if claimed is False:
                active_task_id = cache.get(cache_key)
                if active_task_id:
                    return Response({
                        "status": "queued",
                        "task_id": active_task_id,
                        "reused": True,
                        "message": "Competitor research is already being queued. Reusing the active task.",
                    })

            task = fetch_competitors_async_task.apply_async(
                kwargs={
                    'deal_id': str(deal.id),
                    'instruction': instruction,
                    'existing_competitors': existing_competitors,
                },
                queue='high_priority',
                task_id=task_id,
            )
            return Response({
                "status": "queued",
                "task_id": task.id,
                "reused": False,
                "message": "Competitor research queued as interactive AI work.",
            })
        except Exception as e:
            if 'cache_key' in locals() and 'task_id' in locals() and cache.get(cache_key) == task_id:
                cache.delete(cache_key)
            logger.error(f"Failed to trigger async competitors task for deal {deal.id}: {str(e)}")
            return Response({"error": f"Failed to initialize competitors research: {str(e)}"}, status=500)

    @action(detail=True, methods=['get'], url_path='fetch_competitors_status/(?P<task_id>[^/.]+)')
    def fetch_competitors_status(self, request, pk=None, task_id=None):
        """
        Polls the execution status of the competitor research background task.
        """
        from celery.result import AsyncResult
        expected_task_id = cache.get(_competitor_research_cache_key(pk))
        if not expected_task_id or str(expected_task_id) != str(task_id):
            return Response(
                {"status": "FAILURE", "error": "This competitor task does not belong to the requested deal or has expired."},
                status=status.HTTP_404_NOT_FOUND,
            )
        res = AsyncResult(task_id)
        if res.status == 'SUCCESS':
            data = res.result or {}
            if "error" in data:
                return Response({"status": "FAILURE", "error": data["error"]}, status=200)
            from .services.competitor_intelligence import annotate_existing_competitors
            competitors = annotate_existing_competitors(self.get_object(), data.get("competitors", []))
            if not competitors:
                return Response({
                    "status": "FAILURE",
                    "error": data.get("message", "Live web search returned no grounded competitors."),
                    "response": data.get("response", ""),
                    "competitors": [],
                    "diagnostics": data.get("diagnostics", {}),
                })
            return Response({
                "status": "SUCCESS",
                "response": data.get("response", ""),
                "competitors": competitors,
                "message": data.get("message", "Competitor research completed."),
                "diagnostics": data.get("diagnostics", {}),
            })
        elif res.status == 'FAILURE':
            return Response({
                "status": "FAILURE",
                "error": str(res.info or "Background execution failed unexpectedly.")
            }, status=200)
        
        return Response({
            "status": res.status,  # PENDING, STARTED, RETRY
        })

    @action(detail=True, methods=['post'])
    def fetch_company_news(self, request, pk=None):
        """
        Queues Claude web-search public-domain company news research and persists
        each completed run as a dated memo document.
        """
        deal = self.get_object()

        instruction = request.data.get("instruction", "")
        existing_news = request.data.get("existing_news", [])

        if request.data.get("sync"):
            try:
                from .tasks import fetch_company_news_async_task
                result = fetch_company_news_async_task(
                    deal_id=str(deal.id),
                    instruction=instruction,
                    existing_news=existing_news
                )
                if result.get("error"):
                    return Response({"status": "FAILURE", "error": result["error"]}, status=500)
                return Response({
                    "status": "SUCCESS",
                    **result,
                    "message": "Company news research completed and saved.",
                })
            except Exception as e:
                logger.error(f"Failed to run synchronous company news research for deal {deal.id}: {str(e)}", exc_info=True)
                return Response({"error": f"Failed to run company news research: {str(e)}"}, status=500)

        try:
            from celery.result import AsyncResult
            from celery.states import READY_STATES
            from .tasks import fetch_company_news_async_task

            cache_key = _company_news_research_cache_key(deal.id)
            existing_task_id = cache.get(cache_key)
            if existing_task_id:
                existing_status = AsyncResult(existing_task_id).status
                if existing_status not in READY_STATES:
                    return Response({
                        "status": "queued",
                        "task_id": existing_task_id,
                        "reused": True,
                        "message": "Company news research is already running. Reusing the active task.",
                    })
                cache.delete(cache_key)

            task_id = str(uuid.uuid4())
            claimed = cache.add(
                cache_key,
                task_id,
                timeout=COMPANY_NEWS_RESEARCH_LOCK_SECONDS,
            )
            if claimed is False:
                active_task_id = cache.get(cache_key)
                if active_task_id:
                    return Response({
                        "status": "queued",
                        "task_id": active_task_id,
                        "reused": True,
                        "message": "Company news research is already being queued. Reusing the active task.",
                    })

            task = fetch_company_news_async_task.apply_async(
                kwargs={
                    "deal_id": str(deal.id),
                    "instruction": instruction,
                    "existing_news": existing_news,
                },
                queue='high_priority',
                task_id=task_id,
            )
            return Response({
                "status": "queued",
                "task_id": task.id,
                "reused": False,
                "message": "Company news research background task successfully initialized.",
            })
        except Exception as e:
            if 'cache_key' in locals() and 'task_id' in locals() and cache.get(cache_key) == task_id:
                cache.delete(cache_key)
            logger.error(f"Failed to trigger async company news task for deal {deal.id}: {str(e)}", exc_info=True)
            return Response({"error": f"Failed to initialize company news research: {str(e)}"}, status=500)

    @action(detail=True, methods=['get'], url_path='fetch_company_news_status/(?P<task_id>[^/.]+)')
    def fetch_company_news_status(self, request, pk=None, task_id=None):
        """
        Polls the execution status of the company news research background task.
        """
        from celery.result import AsyncResult
        res = AsyncResult(task_id)
        if res.status == 'SUCCESS':
            data = res.result or {}
            if "error" in data:
                return Response({"status": "FAILURE", "error": data["error"]}, status=200)
            return Response({
                "status": "SUCCESS",
                **data,
            })
        elif res.status == 'FAILURE':
            return Response({
                "status": "FAILURE",
                "error": str(res.info or "Background company news research failed unexpectedly."),
            }, status=200)

        return Response({"status": res.status})

    @action(detail=True, methods=['post'])
    def save_competitors(self, request, pk=None):
        """
        Queues selected competitors for the ordered CIN -> VI -> embedding pipeline.
        Competitor research is stored as competitor VI relations, not as deal documents.
        """
        deal = self.get_object()
        competitors_text = request.data.get("competitors_text")
        if "competitors" in request.data and not request.data.get("competitors"):
            return Response({"error": "Select at least one competitor to save."}, status=400)

        competitors = []
        try:
            from .services.competitor_intelligence import (
                competitor_names_from_payload,
                competitor_names_from_text,
            )

            requested_competitors = request.data.get("competitors")
            requested_competitor_name = request.data.get("competitor_name")
            if requested_competitor_name:
                competitors = [{"name": requested_competitor_name, "notes": ""}]
            elif requested_competitors:
                competitors = competitor_names_from_payload(requested_competitors, limit=10)
            else:
                competitors = competitor_names_from_text(competitors_text, limit=10)

            if not competitors:
                return Response({"error": "Select at least one competitor to save."}, status=400)
        except Exception as vi_err:
            logger.warning(f"Failed to parse competitor VI enrichment request: {str(vi_err)}")
            return Response({"error": f"Failed to parse selected competitors: {str(vi_err)}"}, status=400)

        from .tasks import enrich_competitors_vi_async_task
        task = enrich_competitors_vi_async_task.apply_async(
            kwargs={
                "deal_id": str(deal.id),
                "competitors": competitors,
                "limit": 10,
            },
            queue='high_priority'
        )

        return Response({
            "status": "queued",
            "task_id": task.id,
            "message": "Selected competitors queued: private companies use CIN/VI, listed public companies use Screener, then profiles are embedded.",
        })

    @action(detail=True, methods=['get'], url_path='competitor_vi_status/(?P<task_id>[^/.]+)')
    def competitor_vi_status(self, request, pk=None, task_id=None):
        """
        Polls the execution status of the competitor VI enrichment background task.
        """
        from celery.result import AsyncResult
        res = AsyncResult(task_id)
        if res.status == 'SUCCESS':
            data = res.result or {}
            if data.get("status") == "FAILURE" or "error" in data:
                return Response({
                    "status": "FAILURE",
                    "error": data.get("error", "Competitor VI enrichment failed."),
                }, status=200)
            return Response({
                "status": "SUCCESS",
                "vi_enrichment": data.get("vi_enrichment") or {"enriched": [], "failed": [], "skipped": []},
                "enrichment": data.get("enrichment") or data.get("vi_enrichment") or {"enriched": [], "failed": [], "skipped": []},
            })
        if res.status == 'FAILURE':
            return Response({
                "status": "FAILURE",
                "error": str(res.info or "Background competitor VI enrichment failed unexpectedly."),
            }, status=500)

        return Response({"status": res.status})



from rest_framework.views import APIView
from deals.services.venture_intelligence import (
    VentureIntelligenceFetchError,
    VentureIntelligenceService,
)
from deals.serializers import VentureIntelligenceCompanyProfileSerializer
from deals.models import VentureIntelligenceCompanyProfile

class VentureIntelligenceResolveCinView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request):
        company_name = request.data.get("company_name")
        cin = request.data.get("cin")

        if not company_name and not cin:
            return Response({"error": "Either company_name or cin is required"}, status=400)

        vi_service = VentureIntelligenceService()
        resolution = vi_service.resolve_company_identity(company_name=company_name, cin=cin)
        status_code = 200 if resolution.get("is_valid") else 404
        return Response({
            "success": bool(resolution.get("is_valid")),
            "cin": resolution.get("cin"),
            "entity_name": resolution.get("entity_name"),
            "confidence": resolution.get("confidence"),
            "source": resolution.get("source"),
            "cin_candidates": serialize_vi_cin_candidates(resolution),
            "message": "Resolved CIN successfully." if resolution.get("is_valid") else resolution.get("error") or "Could not resolve a valid CIN.",
        }, status=status_code)


class VentureIntelligencePreviewView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request):
        company_name = request.data.get("company_name")
        cin = request.data.get("cin")
        
        if not company_name and not cin:
            return Response({"error": "Either company_name or cin is required"}, status=400)
            
        try:
            vi_service = VentureIntelligenceService()
            data, resolution = vi_service.fetch_resolved_company_details(company_name=company_name, cin=cin)
            data["resolved_cin"] = resolution.get("cin") or cin
            data["resolved_name"] = resolution.get("entity_name") or company_name
            data["resolution"] = {
                "cin": resolution.get("cin"),
                "entity_name": resolution.get("entity_name"),
                "confidence": resolution.get("confidence"),
                "source": resolution.get("source"),
                "is_valid": resolution.get("is_valid"),
                "cin_candidates": serialize_vi_cin_candidates(resolution),
                "used_cin": resolution.get("cin"),
            }
            return Response(data)
        except VentureIntelligenceFetchError as e:
            return Response({
                "success": False,
                "status": "partial",
                "resolved_cin": e.resolved_cin,
                "entity_name": e.resolution.get("entity_name"),
                "resolution": {
                    "cin": e.resolved_cin,
                    "entity_name": e.resolution.get("entity_name"),
                    "confidence": e.resolution.get("confidence"),
                    "source": e.resolution.get("source"),
                    "is_valid": True,
                    "cin_candidates": serialize_vi_cin_candidates(e.resolution),
                },
                "message": str(e),
                "error": str(e),
            }, status=206)
        except ValueError as e:
            return Response({"success": False, "message": str(e), "error": str(e)}, status=404)
        except Exception as e:
            return Response({"error": f"Failed to fetch from Venture Intelligence: {str(e)}"}, status=500)


class DealEnrichView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request, pk):
        try:
            deal = Deal.objects.get(id=pk)
        except Deal.DoesNotExist:
            return Response({"error": "Deal not found"}, status=404)

        company_name = request.data.get("company_name")
        cin = request.data.get("cin")
        relation_type = request.data.get("relation_type", "target")
        raw_data = request.data.get("raw_data")
        
        if relation_type not in ["target", "competitor"]:
            return Response({"error": "Invalid relation_type. Must be 'target' or 'competitor'"}, status=400)

        if relation_type == "target" and deal.title:
            from .services.deal_field_synthesis import DealFieldSynthesisService

            # The database title may have changed after the browser loaded the
            # deal. Prefer that current canonical title over stale request data,
            # while still allowing a supplied legal name for placeholder deals.
            if not DealFieldSynthesisService._is_placeholder_title(deal.title, set()):
                company_name = deal.title

        if not company_name and not cin:
            company_name = deal.title  # Fallback to deal title if empty

        if request.data.get("async"):
            from .tasks import enrich_deal_vi_async_task
            audit_log = AIRuntimeService.create_audit_log(
                source_type="deal_enrichment",
                source_id=str(deal.id),
                context_label=f"Venture Intelligence: {deal.title}",
                skill=AIRuntimeService.get_skill("venture_intelligence_enrichment"),
                status="PENDING",
                is_success=False,
                system_prompt="Queued for Venture Intelligence enrichment.",
                user_prompt=(
                    f"Enrich {relation_type} company "
                    f"{company_name or cin or deal.title} for deal {deal.title}."
                ),
                source_metadata={
                    "deal_id": str(deal.id),
                    "deal_title": deal.title,
                    "relation_type": relation_type,
                    "company_name": company_name,
                    "cin": cin,
                    "result_route": f"/deals/{deal.id}?tab={'competitors' if relation_type == 'competitor' else 'key-financials'}#venture-intelligence-section",
                },
            )
            task = enrich_deal_vi_async_task.apply_async(
                kwargs={
                    "deal_id": str(deal.id),
                    "company_name": company_name,
                    "cin": cin,
                    "relation_type": relation_type,
                    "raw_data": raw_data,
                    "audit_log_id": str(audit_log.id),
                },
                queue='high_priority'
            )
            audit_log.celery_task_id = task.id
            audit_log.save(update_fields=["celery_task_id"])
            return Response({
                "status": "queued",
                "task_id": task.id,
                "audit_log_id": str(audit_log.id),
                "message": f"Queued {relation_type} Venture Intelligence enrichment.",
            })

        vi_service = VentureIntelligenceService()
        try:
            profile = vi_service.enrich_deal(
                deal_id=deal.id,
                company_name=company_name,
                cin=cin,
                relation_type=relation_type,
                raw_data=raw_data,
            )
            serializer = VentureIntelligenceCompanyProfileSerializer(profile)
            return Response({
                "status": "success",
                "message": f"Successfully enriched deal with {relation_type} company profile.",
                "profile": serializer.data
            })
        except VentureIntelligenceFetchError as e:
            profile = vi_service.persist_resolved_cin(
                deal_id=deal.id,
                resolution=e.resolution,
                relation_type=relation_type,
                fetch_error=e,
            )
            serializer = VentureIntelligenceCompanyProfileSerializer(profile)
            return Response({
                "status": "partial",
                "message": "CIN resolved, but Venture Intelligence profile fetch failed.",
                "resolved_cin": e.resolved_cin,
                "profile": serializer.data,
                "error": str(e),
            }, status=206)
        except ValueError as e:
            logger.info(f"VI data unavailable for Deal {deal.id}: {e}")
            return Response({"error": str(e), "message": str(e)}, status=404)
        except Exception as e:
            logger.error(f"Enrichment failed for Deal {deal.id}: {e}", exc_info=True)
            return Response({"error": f"Enrichment failed: {str(e)}"}, status=500)


class DealEnrichStatusView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request, pk, task_id):
        from celery.result import AsyncResult

        result = AsyncResult(task_id)
        audit_log = AIAuditLog.objects.filter(celery_task_id=task_id).only("id").first()
        audit_log_id = str(audit_log.id) if audit_log else None
        if result.status == 'SUCCESS':
            data = result.result or {}
            if data.get("status") == "PARTIAL":
                profile = VentureIntelligenceCompanyProfile.objects.filter(id=data.get("profile_id")).first()
                return Response({
                    "status": "PARTIAL",
                    "resolved_cin": data.get("resolved_cin"),
                    "profile": VentureIntelligenceCompanyProfileSerializer(profile).data if profile else None,
                    "error": data.get("error"),
                    "audit_log_id": data.get("audit_log_id") or audit_log_id,
                })
            if data.get("status") == "FAILURE" or "error" in data:
                return Response({
                    "status": "FAILURE",
                    "error": data.get("error", "VI enrichment failed."),
                    "audit_log_id": data.get("audit_log_id") or audit_log_id,
                }, status=200)

            profile = VentureIntelligenceCompanyProfile.objects.filter(id=data.get("profile_id")).first()
            return Response({
                "status": "SUCCESS",
                "profile": VentureIntelligenceCompanyProfileSerializer(profile).data if profile else None,
                "audit_log_id": data.get("audit_log_id") or audit_log_id,
            })

        if result.status == 'FAILURE':
            return Response({
                "status": "FAILURE",
                "error": str(result.info or "Background VI enrichment failed unexpectedly."),
                "audit_log_id": audit_log_id,
            }, status=500)

        return Response({"status": result.status, "audit_log_id": audit_log_id})


class DealInternalFinancialFillView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request, pk):
        try:
            deal = Deal.objects.get(id=pk)
        except Deal.DoesNotExist:
            return Response({"error": "Deal not found"}, status=404)

        indexed_count = DealDocument.objects.filter(deal=deal, is_indexed=True).count()
        if not indexed_count:
            return Response(
                {"error": "No indexed internal documents are available for this deal."},
                status=400,
            )

        from .tasks import fill_deal_financials_from_documents_task

        audit_log = AIRuntimeService.create_audit_log(
            source_type="internal_financial_profile_fill",
            source_id=str(deal.id),
            context_label=f"Internal financial fill: {deal.title}",
            skill=None,
            status="PENDING",
            is_success=False,
            system_prompt="Queued to fill missing target fields from indexed internal documents only.",
            user_prompt=f"Fill supported missing company and financial fields for {deal.title}.",
            source_metadata={
                "deal_id": str(deal.id),
                "deal_title": deal.title,
                "indexed_document_count": indexed_count,
                "data_policy": "indexed_internal_documents_only",
                "write_policy": "fill_missing_only",
                "web_search_enabled": False,
                "result_route": f"/deals/{deal.id}?tab=key-financials#venture-intelligence-section",
            },
        )
        task = fill_deal_financials_from_documents_task.apply_async(
            kwargs={"deal_id": str(deal.id), "audit_log_id": str(audit_log.id)},
            queue="high_priority",
        )
        audit_log.celery_task_id = task.id
        audit_log.save(update_fields=["celery_task_id"])
        return Response({
            "status": "queued",
            "task_id": task.id,
            "audit_log_id": str(audit_log.id),
            "message": "Internal-document financial fill queued.",
        })
