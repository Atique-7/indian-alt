from types import SimpleNamespace
from unittest.mock import Mock, patch

from django.test import TestCase, override_settings

from ai_orchestrator.models import DocumentChunk
from ai_orchestrator.services.embedding_processor import EmbeddingService
from ai_orchestrator.services.flow_config import UniversalChatFlowService
from ai_orchestrator.services.report_section_evidence import ICReportSectionEvidenceService
from ai_orchestrator.services.universal_chat import UniversalChatService
from deals.models import Deal, DealDocument
from deals.services.document_artifacts import DocumentArtifactService


class RetrievalIntegrityTests(TestCase):
    def setUp(self):
        self.service = EmbeddingService()
        self.service.reranker_model = ""
        self.service.model_name = "test"
        self.service.refresh_deal_profile = Mock()
        self.service._get_embedding = Mock(return_value=None)
        self.deal = Deal.objects.create(title="Fixture")
        self.doc = DealDocument.objects.create(deal=self.deal, title="Report",
            extraction_manifest={"content_sha256": "v1"})
        self.chat = UniversalChatService(Mock(), flow_config=UniversalChatFlowService.build_default_config(),
                                         flow_version=None)
        self.chat.embed_service = self.service

    def index(self, *texts):
        payload = [{"text": text, "metadata": {"chunk_kind": "normalized_text"}} for text in texts]
        with patch.object(DocumentArtifactService, "build_embedding_chunks", return_value=payload):
            return self.service._index_document(self.doc, analysis=False)

    def test_fallback_preserves_fusion_and_all_families(self):
        rows = [DocumentChunk(source_id="same", content=str(i),
                              metadata={"chunk_kind": "text", "family_index": i, "chunk_index": 0})
                for i in range(3)]
        rows[0].distance, rows[2].distance = .12, .16
        fused = self.service._rrf_merge_chunks([rows[0], rows[2]], [rows[1], rows[0]], limit=3)
        self.assertEqual(self.service._rerank_chunks(fused, "query", 3), rows)
        self.service.reranker_model = "test"
        self.service.reranker = Mock()
        for indices in [[0], [1, 1, 2], [-1, 0, 2], [1, 0, 3]]:
            self.service.reranker.rerank.return_value = [{"index": i, "score": i} for i in indices]
            self.assertEqual(self.service._rerank_chunks(fused, "query", 3), rows)
        self.assertIsNone(self.service.validated_scores([{"index": 0, "score": float("nan")}], 1))

    def test_keyword_search_survives_partial_embedding_failure(self):
        self.service._get_embedding.side_effect = [[.1] * 1024, None, None]
        self.assertFalse(self.index("First revenue disclosure", "Specific litigation issue"))
        self.doc.refresh_from_db()
        self.assertFalse(self.doc.is_indexed)
        self.assertEqual(DocumentChunk.objects.count(), 2)
        hits = self.service.search_global_chunks("litigation", deal_ids=[str(self.deal.pk)])
        self.assertEqual([hit.content for hit in hits], ["Specific litigation issue"])
        self.assertEqual(hits[0].retrieval_sources, ["sparse"])
        self.assertEqual(hits[0].metadata["source_hash"], "v1")

    def test_atomic_refresh_and_reuse_only_for_identical_input(self):
        self.service._get_embedding.return_value = [.1] * 1024
        self.assertTrue(self.index("First revenue disclosure"))
        prior = DocumentChunk.objects.get()
        with patch.object(self.service, "_refresh_search_vectors", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                self.index("Second revenue disclosure")
        self.assertEqual(DocumentChunk.objects.get().id, prior.id)
        self.service._get_embedding.return_value = None
        self.assertTrue(self.index("First revenue disclosure"))
        self.assertFalse(self.index("Different revenue disclosure"))
        self.assertIsNone(DocumentChunk.objects.get().embedding)

    def test_stale_worker_cannot_replace_later_version(self):
        self.index("Initial filing evidence")
        DealDocument.objects.filter(pk=self.doc.pk).update(extraction_manifest={"content_sha256": "v2"})
        self.assertFalse(self.index("Delayed job result"))
        self.assertEqual(DocumentChunk.objects.get().content, "Initial filing evidence")
        self.doc.refresh_from_db()
        report = ICReportSectionEvidenceService(deal=self.deal, documents=[self.doc], embedding_service=self.service)
        self.assertFalse(report._current_source(DocumentChunk.objects.get()))

    def test_empty_or_disjoint_scope_never_searches(self):
        for key in ["source_ids", "source_types", "deal_ids"]:
            self.assertEqual(self.service.search_global_chunks("revenue", **{key: []}), [])
        for deals, ids in [([], None), ([self.deal], []), ([self.deal], ["other"])]:
            results, _ = self.chat._search_ranked_chunks(
                {"_evidence_source_ids": ["allowed"]}, deals, document_ids=ids)
            self.assertEqual(results, [])
        self.service._get_embedding.assert_not_called()

    @override_settings(RAG_BM25_ENABLED=True)
    def test_bm25_rescue_retains_scope_and_explicit_phrases(self):
        self.index("Wipro revenue FY26 operating profit")
        self.service.chunk_and_embed("Wipro revenue growth March 2026", self.deal, "document", "other")
        scope = dict(source_ids=[str(self.doc.pk)], deal_ids=[str(self.deal.pk)])
        hits = self.service.search_global_chunks("Wipro sales revenue March 2026", **scope)
        self.assertEqual([hit.source_id for hit in hits], [str(self.doc.pk)])
        self.assertTrue(hits[0].lexical_relaxed)
        self.assertFalse(self.service.search_global_chunks('"Wipro sales"', **scope))

    def test_incompatible_dense_spaces_are_not_mixed(self):
        self.service._get_embedding.return_value = [.1] * 1024
        self.index("Operating revenue statements")
        self.service.model_name = "other"
        self.assertFalse(self.service.search_global_chunks("unrelated"))
        self.assertEqual(len(self.service.search_global_chunks("revenue")), 1)

    def test_identical_text_distinct_evidence_locations(self):
        report = ICReportSectionEvidenceService(deal=self.deal, documents=[self.doc])
        items = [SimpleNamespace(content="Revenue 100", source_id=str(self.doc.pk),
                                 metadata={"sheet_name": "P&L", "cell_range": addr})
                 for addr in ("A1", "B1")]
        self.assertNotEqual(report._identity(items[0]), report._identity(items[1]))

    def test_missing_match_does_not_cite_recent_upload(self):
        self.index("Operating revenue statements")
        hits, _ = self.chat._search_ranked_chunks(
            {"user_query": "litigation"}, [self.deal], document_ids=[str(self.doc.pk)])
        self.assertEqual(hits, [])

    def test_annual_identity(self):
        from ai_orchestrator.services.report_financial_format import annual_period_matches
        from deals.services.financial_snapshot import period_from_headers

        for label in ("FY25E", "FY25 budget", "Q1 FY25", "CY25", "AY25", "2024-25E"):
            period = period_from_headers([label])
            fact = {"period": period["key"], "resolved_period": period}
            with self.subTest(label=label):
                self.assertFalse(annual_period_matches("FY25", fact))
                self.assertFalse(annual_period_matches("FY25A", fact))
        self.assertTrue(annual_period_matches("FY25E", {"period": "FY25 forecast"}))
        self.assertTrue(annual_period_matches("FY25", {"period": "FY24-25A"}))

    @patch.object(DocumentArtifactService, "SPREADSHEET_EMBEDDING_CHARS_PER_CHUNK", 20)
    def test_wide_row_preserves_exact_cells_and_label(self):
        cells = [{"coordinate": col+"7", "value": value}
                 for col, value in zip("ABC", ["Revenue", "123456789", "987654321"])]
        chunks = DocumentArtifactService._spreadsheet_manifest_chunks(
            {"sheets": [{"name": "Model", "cells": cells}]}, base_metadata={})
        self.assertEqual([x["metadata"]["cell_range"] for x in chunks], ["A7:A7", "B7:B7", "C7:C7"])
        self.assertEqual(chunks[-1]["text"], "C7=987654321")
        self.assertEqual(chunks[-1]["metadata"]["row_context"], "Revenue")
