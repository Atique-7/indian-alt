import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch
import requests
from types import SimpleNamespace


from django.core.management import call_command
from django.core.cache import cache
from django.db import transaction
from django.test import SimpleTestCase, TestCase, TransactionTestCase, override_settings
from django.contrib.auth.models import User
from rest_framework.test import APIClient
from django.urls import reverse

from ai_orchestrator.models import AIAuditLog, DealRetrievalProfile, DocumentChunk
from ai_orchestrator.serializers import AIAuditLogSerializer
from ai_orchestrator.services.embedding_processor import EmbeddingService
from deals.models import (
    AnalysisKind, Deal, DealAnalysis, DealDocument, InitialAnalysisStatus,
    VentureIntelligenceCompanyProfile, VentureIntelligenceFinancialStatement, VentureIntelligenceCompanyRelation,
    VentureIntelligenceExecutive, VentureIntelligencePEInvestment, VentureIntelligenceAngelInvestment,
    VentureIntelligenceIncubationInvestment, VentureIntelligencePEExit, VentureIntelligencePEIPO,
    VentureIntelligenceMergerAcquisition, VentureIntelligenceEpfoData, VentureIntelligenceSimilarCompany,
    VentureIntelligenceRelationType
)
from deals.serializers import DealDetailSerializer, DealListSerializer, DealSerializer
from accounts.models import Profile
from contacts.serializers import ContactSerializer
from contacts.models import Contact
from banks.models import Bank
from deals.services.deal_creation import DealCreationService
from deals.services.document_artifacts import DocumentArtifactService
from deals.services.contact_linking import sync_contact_deal_links
from deals.services.folder_analysis import FolderAnalysisService
from deals.services.bulk_sync_resolution import folder_aliases, resolve_existing_deal, synthesis_canonical_title
from deals.tasks import (
    analyze_additional_documents_async,
    fetch_company_news_async_task,
    analyze_selection_async,
    enrich_deal_vi_async_task,
    enrich_competitors_vi_async_task,
    fetch_competitors_async_task,
    process_single_document_async,
)
from deals.services.competitor_intelligence import competitor_names_from_payload
from deals.services.competitor_web_research import CompetitorWebResearchService
from ai_orchestrator.services.search_provider import SearXNGProviderService
from deals.services.screener import ScreenerCompanyService, _normalize_screener_url
from deals.services.venture_intelligence import (
    VentureIntelligenceFetchError,
    VentureIntelligenceService,
)
from deals.services.analysis_next_steps import inspect_analysis_next_steps


class DealLedgerSerializerTests(TestCase):
    def test_competitors_include_only_explicitly_selected_relations(self):
        deal = Deal.objects.create(
            title="Selected competitors",
            competitor_candidates=[{"name": "Candidate only"}],
        )
        selected = VentureIntelligenceCompanyProfile.objects.create(name="Selected peer")
        target = VentureIntelligenceCompanyProfile.objects.create(name="Target company")
        VentureIntelligenceCompanyRelation.objects.create(
            deal=deal,
            company_profile=selected,
            relation_type=VentureIntelligenceRelationType.COMPETITOR,
        )
        VentureIntelligenceCompanyRelation.objects.create(
            deal=deal,
            company_profile=target,
            relation_type=VentureIntelligenceRelationType.TARGET,
        )

        names = DealListSerializer().get_competitor_names(deal)

        self.assertEqual(names, ["Selected peer"])

    def test_risks_are_extracted_from_the_analysis_report(self):
        deal = Deal(title="Risk extraction")
        deal.latest_analysis_json = {
            "analyst_report": """
## Risk Factors

| Key Risk | Probability | Mitigants and IA comments |
| :--- | :--- | :--- |
| Customer concentration | High | Validate contracts |
| Working-capital intensity | Medium | Review cash conversion |

## Investment Rationale

Strong category growth.
"""
        }

        risks = DealListSerializer().get_analysis_risks(deal)

        self.assertEqual(risks, ["Customer concentration", "Working-capital intensity"])


class DealAssignmentCapabilityTests(TestCase):
    def setUp(self):
        self.deal = Deal.objects.create(title="Capability test deal")
        self.member_user = User.objects.create_user(username="member@example.com")
        self.member = Profile.objects.create(
            user=self.member_user,
            email="member@example.com",
            name="Member",
        )
        self.assignee = Profile.objects.create(
            email="assignee@example.com",
            name="Assignee",
        )

    def serializer(self, profile, *, data=None):
        request = SimpleNamespace(user=profile.user)
        kwargs = {
            "partial": True,
            "context": {"request": request},
        }
        if data is not None:
            kwargs["data"] = data
        return DealSerializer(self.deal, **kwargs)

    def test_rejects_assignment_changes_without_capability(self):
        serializer = self.serializer(
            self.member,
            data={"responsibility": [str(self.assignee.id)]},
        )

        self.assertFalse(serializer.is_valid())
        self.assertIn("responsibility", serializer.errors)

    def test_allows_assignment_changes_with_capability(self):
        self.member.can_manage_deal_assignments = True
        self.member.save(update_fields=["can_manage_deal_assignments"])
        serializer = self.serializer(
            self.member,
            data={"responsibility": [str(self.assignee.id)]},
        )

        self.assertTrue(serializer.is_valid(), serializer.errors)
        serializer.save()
        self.assertEqual(list(self.deal.responsibility.all()), [self.assignee])

    def test_exposes_capability_to_the_deal_editor(self):
        self.member.can_manage_deal_assignments = True
        self.member.save(update_fields=["can_manage_deal_assignments"])

        self.assertTrue(self.serializer(self.member).data["can_manage_responsibility"])


class AnalysisNextStepsInspectionTests(SimpleTestCase):
    def test_extracts_section_and_canonical_task_tables(self):
        report = r"""
## Key Financials
| Next steps / further diligence / red flags | Details |
| :--- | :--- |
| **Financial Validation** | Request audited statements.<br>Validate revenue. |

## Next Steps
| Serial Number | Tasks / Next Step | Task Owner | Task assigned to | Status |
| :--- | :--- | :--- | :--- | :--- |
| 1 | Request audited statements. | Analyst | Deal Team | Pending |
"""

        result = inspect_analysis_next_steps(report)

        self.assertEqual(result["summary"]["section_tables"], 1)
        self.assertEqual(result["summary"]["canonical_task_tables"], 1)
        self.assertEqual(result["summary"]["task_candidates"], 2)
        section_task, canonical_task = result["tasks"]
        self.assertEqual(section_task["source_section"], "Key Financials")
        self.assertEqual(section_task["category"], "Financial Validation")
        self.assertEqual(section_task["task"], "Request audited statements.\nValidate revenue.")
        self.assertIn("assignee", section_task["missing_fields"])
        self.assertEqual(canonical_task["owner"], "Analyst")
        self.assertEqual(canonical_task["assignee"], "Deal Team")
        self.assertEqual(canonical_task["status"], "Pending")
        self.assertEqual(canonical_task["missing_fields"], ["priority", "due_date"])

    def test_extracts_generated_exact_action_schema_and_legacy_aliases(self):
        report = """
## Next Steps
| SN | Question / Risk | Exact Action | Why it Matters | Required Document / Evidence | Owner | Assignee | Status | Target Date | Dependency | Expected Output |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.1 | Revenue recognition | Reconcile monthly MIS revenue to audited revenue. | Establish the underwriting base. | MIS and audited statements | Finance | Deal Team | Pending | Before IC | Data-room access | Signed reconciliation |
"""

        result = inspect_analysis_next_steps(report)

        self.assertEqual(result["summary"]["canonical_task_tables"], 1)
        self.assertEqual(result["summary"]["task_candidates"], 1)
        task = result["tasks"][0]
        self.assertEqual(task["serial_number"], "1.1")
        self.assertEqual(task["category"], "Revenue recognition")
        self.assertEqual(task["task"], "Reconcile monthly MIS revenue to audited revenue.")
        self.assertEqual(task["owner"], "Finance")
        self.assertEqual(task["assignee"], "Deal Team")
        self.assertEqual(task["status"], "Pending")
        self.assertEqual(task["due_date"], "Before IC")
        self.assertEqual(task["missing_fields"], ["priority"])

    def test_extracts_new_canonical_schema_with_all_task_fields(self):
        report = """
## Next Steps
| Serial Number | Category / Question or Risk | Task / Exact Action | Why It Matters | Required Document / Evidence | Owner | Assignee | Status | Priority | Due Date / Timing | Dependency | Expected Output |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Customer concentration | Obtain the top-20 customer schedule and test retention. | Tests revenue durability. | Customer schedule | Commercial DD | Deal Team | Pending | High | Before IC | NDA | Retention analysis |
"""

        task = inspect_analysis_next_steps(report)["tasks"][0]

        self.assertEqual(task["serial_number"], "1")
        self.assertEqual(task["category"], "Customer concentration")
        self.assertEqual(task["task"], "Obtain the top-20 customer schedule and test retention.")
        self.assertEqual(task["priority"], "High")
        self.assertEqual(task["due_date"], "Before IC")
        self.assertEqual(task["missing_fields"], [])

    def test_extracts_action_table_and_ignores_analysis_table(self):
        report = """
## Transaction
| Item | Action | Priority |
| --- | --- | --- |
| Valuation Basis | Understand the valuation rationale. | High |

| Metric | Value |
| --- | --- |
| Revenue | INR 10 Cr |
"""

        result = inspect_analysis_next_steps(report)

        self.assertEqual(result["summary"]["action_tables"], 1)
        self.assertEqual(len(result["tables"]), 1)
        self.assertEqual(result["tasks"][0]["task"], "Understand the valuation rationale.")
        self.assertEqual(result["tasks"][0]["priority"], "High")

    def test_preserves_escaped_pipes_inside_cells(self):
        report = r"""
## Next Steps
| Task | Owner | Status |
| --- | --- | --- |
| Compare base \| downside cases | Analyst | Pending |
"""

        task = inspect_analysis_next_steps(report)["tasks"][0]

        self.assertEqual(task["task"], "Compare base | downside cases")


@override_settings(
    SEARXNG_BASE_URL="http://search.internal:8888",
    SEARXNG_TIMEOUT=7,
    SEARXNG_MAX_RESULTS=10,
    SEARXNG_SEARCH_WORKERS=2,
    SEARXNG_CACHE_TTL=0,
    AI_WEB_SEARCH_AUDIT_ENABLED=False,
)
class SearXNGProviderTests(SimpleTestCase):
    def setUp(self):
        planner = patch("ai_orchestrator.services.search_query_planner.SearchQueryPlanner.plan")
        self.planner = planner.start()
        self.addCleanup(planner.stop)
        self.planner.side_effect = lambda queries, sanitize, **kwargs: {
            "source": "vm", "intent": "general", "queries": queries, "time_range": None,
        }

    @override_settings(
        SEARXNG_ENGINES=[
            "duckduckgo web", "duckduckgo news", "duckduckgo", "bing news",
            "bing", "brave.news", "brave", "mwmbl", "wikipedia", "wikidata",
        ]
    )
    def test_query_specific_engine_subsets_are_small_and_intent_aware(self):
        service = SearXNGProviderService()

        news_engines = service._engine_subset("Razorpay latest RBI licence news")
        profile_engines = service._engine_subset("Who is Razorpay and what is its business model?")

        self.assertLessEqual(len(news_engines), 3)
        self.assertLessEqual(len(profile_engines), 3)
        self.assertTrue(set(news_engines).issubset({"duckduckgo news", "bing news", "brave.news", "brave", "mwmbl"}))
        self.assertTrue(set(profile_engines).issubset({"duckduckgo web", "brave", "bing", "wikipedia", "wikidata"}))
        self.assertNotEqual(news_engines, profile_engines)

    @patch("ai_orchestrator.services.search_provider.requests.get")
    def test_search_many_uses_configured_url_and_deduplicates_sources(self, mock_get):
        def response_for_query(*args, **kwargs):
            query = kwargs["params"]["q"]
            response = MagicMock()
            response.json.return_value = {
                "results": [
                    {"title": f"{query} result", "content": "Evidence", "url": "https://example.com/shared"},
                    {"title": f"{query} unique", "content": "More evidence", "url": f"https://example.com/{query}"},
                ]
            }
            return response

        mock_get.side_effect = response_for_query
        service = SearXNGProviderService()

        results = service.search_many(["alpha", "beta"], results_per_query=2, max_results=10)
        context = service.format_context(results)

        self.assertEqual(service.base_url, "http://search.internal:8888")
        self.assertEqual(len(results), 3)
        self.assertEqual(mock_get.call_count, 2)
        self.assertTrue(all(call.args[0] == "http://search.internal:8888/search" for call in mock_get.call_args_list))
        self.assertIn("[S1]", context)
        self.assertEqual(context.count("https://example.com/shared"), 1)

    def test_trusted_preplanned_search_skips_second_model_planner_call(self):
        service = SearXNGProviderService()
        service._search_results = MagicMock(return_value=[{
            "title": "Competitor evidence",
            "snippet": "Grounded evidence",
            "url": "https://example.com/competitor",
        }])

        results = service.search_results(
            "Acme competitors India",
            num_results=3,
            aggregate_engines=True,
            skip_intent_planning=True,
        )

        self.assertEqual(len(results), 1)
        self.planner.assert_not_called()
        service._search_results.assert_called_once()

    def test_research_search_filters_navigation_and_balances_queries(self):
        service = SearXNGProviderService()
        service._search_results = MagicMock(side_effect=[
            [
                {"title": "Acme Login", "url": "https://acme.example/login", "query": "Acme latest news"},
                {"title": "Acme raises Series C", "url": "https://news.example/acme-series-c", "query": "Acme latest news"},
            ],
            [
                {"title": "Regulator approves Acme licence", "url": "https://regulator.example/acme", "query": "Acme regulatory update"},
            ],
        ])

        results = service.search_many(
            ["Acme latest news", "Acme regulatory update"],
            results_per_query=2,
            max_results=4,
        )

        self.assertEqual(
            [result["title"] for result in results],
            ["Regulator approves Acme licence", "Acme raises Series C"],
        )

    @override_settings(SEARXNG_ENGINES=["brave", "google", "duckduckgo", "bing"])
    @patch("ai_orchestrator.services.search_provider.requests.get")
    def test_aggregate_search_uses_configured_engines_in_one_request(self, mock_get):
        response = MagicMock()
        response.json.return_value = {
            "results": [{
                "title": "Competitor list",
                "content": "Grounded competitor evidence",
                "url": "https://example.com/competitors",
                "engine": "duckduckgo",
            }],
        }
        mock_get.return_value = response

        results = SearXNGProviderService()._search_results(
            "company competitors",
            aggregate_engines=True,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(mock_get.call_count, 1)
        self.assertEqual(
            mock_get.call_args.kwargs["params"]["engines"],
            "brave,google,duckduckgo,bing",
        )

    @override_settings(SEARXNG_ENGINES=["bing", "yep"], SEARXNG_LANGUAGE="en-IN")
    @patch("ai_orchestrator.services.search_provider.requests.get")
    def test_search_distributes_queries_and_falls_back_sequentially(self, mock_get):
        service = SearXNGProviderService()
        engine_order = service._engine_order("competitor research")

        empty_response = MagicMock()
        empty_response.json.return_value = {
            "results": [],
            "unresponsive_engines": [[engine_order[0], "too many requests"]],
        }
        result_response = MagicMock()
        result_response.json.return_value = {
            "results": [{
                "title": "Verified competitor",
                "content": "Evidence",
                "url": "https://example.com/competitor",
                "engine": engine_order[1],
            }],
            "unresponsive_engines": [],
        }
        mock_get.side_effect = [empty_response, result_response]

        results = service._search_results("competitor research")

        self.assertEqual(len(results), 1)
        self.assertEqual(mock_get.call_count, 2)
        self.assertEqual(mock_get.call_args_list[0].kwargs["params"]["engines"], engine_order[0])
        self.assertEqual(mock_get.call_args_list[1].kwargs["params"]["engines"], engine_order[1])
        self.assertTrue(all(call.kwargs["params"]["language"] == "en-IN" for call in mock_get.call_args_list))


@override_settings(
    SEARXNG_BASE_URL="http://search.internal:8888",
    SEARXNG_ENGINES=["brave", "duckduckgo web", "bing"],
    SEARXNG_CACHE_TTL=0,
)
class SearXNGAuditLogTests(TestCase):
    @patch("ai_orchestrator.services.search_provider.requests.get")
    @patch("ai_orchestrator.services.realtime.broadcast_audit_log_update")
    def test_each_search_records_query_attempts_and_results(self, _broadcast, mock_get):
        parent = AIAuditLog.objects.create(
            source_type="deal_enrichment",
            source_id="deal-123",
            context_label="Venture Intelligence: Acme",
            model_used="test",
            system_prompt="",
            user_prompt="",
            raw_response="",
            status="PROCESSING",
        )
        response = MagicMock(status_code=200)
        response.json.return_value = {
            "results": [{
                "title": "Acme company profile",
                "content": "Acme Private Limited has CIN U12345KA2020PTC123456.",
                "url": "https://example.com/acme",
                "engine": "brave",
            }],
        }
        mock_get.return_value = response
        service = SearXNGProviderService(audit_context={
            "source_type": "deal_enrichment",
            "source_id": "deal-123",
            "context_label": "Venture Intelligence: Acme",
            "parent_audit_log_id": str(parent.id),
            "celery_task_id": "task-123",
        })

        results = service._search_results(
            "Acme Private Limited CIN",
            aggregate_engines=True,
        )

        self.assertEqual(len(results), 1)
        audit = AIAuditLog.objects.get(source_type="web_search")
        self.assertEqual(audit.status, "COMPLETED")
        self.assertTrue(audit.is_success)
        self.assertEqual(audit.model_provider, "searxng")
        self.assertEqual(audit.model_used, "searxng")
        self.assertEqual(audit.source_id, "deal-123")
        self.assertEqual(audit.celery_task_id, "task-123")
        self.assertEqual(audit.source_metadata["parent_audit_log_id"], str(parent.id))
        self.assertEqual(audit.parsed_json["result_count"], 1)
        self.assertEqual(audit.parsed_json["results"][0]["url"], "https://example.com/acme")
        self.assertEqual(audit.parsed_json["attempts"][0]["status_code"], 200)
        parent_payload = AIAuditLogSerializer(
            parent,
            context={"include_child_audits": True},
        ).data
        self.assertEqual(parent_payload["child_audits"][0]["parsed_json"]["result_count"], 1)


@override_settings(
    SEARXNG_BASE_URL="http://search.internal:8888",
    SEARXNG_ENGINES=["brave"],
    SEARXNG_CACHE_TTL=0,
    SEARXNG_SEARCH_WORKERS=1,
)
class SearXNGAuditDurabilityTests(TransactionTestCase):
    @patch("ai_orchestrator.services.search_query_planner.SearchQueryPlanner.plan")
    @patch("ai_orchestrator.services.search_provider.requests.get")
    @patch("ai_orchestrator.services.realtime.broadcast_audit_log_update")
    def test_search_audit_survives_caller_transaction_rollback(
        self,
        _broadcast,
        mock_get,
        planner,
    ):
        planner.return_value = {
            "source": "vm",
            "queries": ["Acme Private Limited CIN"],
            "time_range": None,
        }
        response = MagicMock(status_code=200)
        response.json.return_value = {
            "results": [{
                "title": "Acme profile",
                "content": "Registered company result.",
                "url": "https://example.com/acme",
                "engine": "brave",
            }],
        }
        mock_get.return_value = response
        service = SearXNGProviderService(audit_context={
            "source_type": "deal_enrichment",
            "source_id": "deal-rollback-test",
        })

        with self.assertRaises(RuntimeError):
            with transaction.atomic():
                results = service.search_many(["Acme"])
                self.assertEqual(len(results), 1)
                raise RuntimeError("simulate failed VI enrichment")

        audit = AIAuditLog.objects.get(
            source_type="web_search",
            source_id="deal-rollback-test",
        )
        self.assertEqual(audit.status, "COMPLETED")
        self.assertEqual(audit.parsed_json["result_count"], 1)


@override_settings(VLLM_TEXT_MODEL="configured-local-model")
class GroundedCompetitorWebResearchTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        call_command("seed_ai_prompts", verbosity=0)

    @patch("deals.services.screener.ScreenerCompanyService.search_company")
    def test_two_searches_extract_and_classify_grounded_competitors(self, mock_screener_search):
        search_service = SearXNGProviderService()
        evidence_results = [{
            "title": "Quick commerce competitors and ownership",
            "snippet": "Shadowfax is listed on NSE with ticker SHADOWFAX. Blinkit is a privately held quick-commerce competitor.",
            "url": "https://example.com/quick-commerce",
            "query": "single query",
        }]
        search_service.search_results = MagicMock(return_value=evidence_results)

        llm_service = MagicMock()
        llm_service.execute_standard.return_value = {
            "response": json.dumps({"competitors": [
                {
                    "company_name": "Shadowfax",
                    "company_type": "listed_public",
                    "classification_confidence": 0.95,
                    "exchange": "NSE",
                    "ticker": "SHADOWFAX",
                    "classification_source": "Shadowfax is listed on NSE with ticker SHADOWFAX.",
                    "evidence_urls": ["https://example.com/quick-commerce"],
                },
                {
                    "company_name": "Blinkit",
                    "company_type": "private",
                    "classification_confidence": 0.9,
                    "classification_source": "Evidence describes Blinkit as privately held.",
                    "evidence_urls": ["https://example.com/quick-commerce"],
                },
            ]}),
        }
        competitor_response = llm_service.execute_standard.return_value
        llm_service.execute_standard.side_effect = [
            {"response": json.dumps({
                "public_query": "India listed quick commerce logistics peers NSE BSE",
                "private_query": '"Zepto" private quick commerce competitors India',
                "inferred_category": "quick commerce and last-mile delivery",
            })},
            competitor_response,
            competitor_response,
        ]
        mock_screener_search.side_effect = lambda name: (
            {
                "company_name": "Shadowfax Technologies Ltd",
                "ticker": "SHADOWFAX",
                "screener_url": "https://www.screener.in/company/SHADOWFAX/",
            }
            if name == "Shadowfax"
            else {}
        )
        service = CompetitorWebResearchService(search_service=search_service, llm_service=llm_service)
        service._enrich_evidence = MagicMock(side_effect=lambda **kwargs: kwargs["results"])

        result = service.research(
            company_name="Zepto",
            sector="Quick commerce",
            location="India",
            tracking_context={
                "source_id": "test-deal",
                "context_label": "Competitor research: Zepto",
            },
        )

        self.assertEqual(search_service.search_results.call_count, 2)
        search_queries = [call.args[0] for call in search_service.search_results.call_args_list]
        self.assertIn("India listed quick commerce logistics peers NSE BSE", search_queries)
        self.assertIn('"Zepto" private quick commerce competitors India', search_queries)
        self.assertTrue(all(call.kwargs["aggregate_engines"] for call in search_service.search_results.call_args_list))
        self.assertEqual(llm_service.execute_standard.call_count, 3)
        self.assertTrue(all(call.args[0]["model"] == "configured-local-model" for call in llm_service.execute_standard.call_args_list))
        self.assertEqual(
            llm_service.execute_standard.call_args.args[0]["response_format"]["type"],
            "json_schema",
        )
        self.assertEqual([item["name"] for item in result["competitors"]], ["Shadowfax", "Blinkit"])
        self.assertEqual(result["competitors"][0]["company_type"], "listed_public")
        self.assertEqual(result["competitors"][0]["evidence_urls"], ["https://example.com/quick-commerce"])
        self.assertEqual(result["competitors"][1]["company_type"], "private")
        self.assertEqual(result["diagnostics"]["search_requests"], 2)
        self.assertEqual(result["diagnostics"]["discovered_candidates"], 2)
        self.assertEqual(result["diagnostics"]["query_plan"]["source"], "vm")
        tracked_stages = list(
            AIAuditLog.objects.filter(pipeline__key="competitor_research")
            .values_list("pipeline_stage__key", flat=True)
        )
        self.assertTrue({
            "query_planner", "public_search", "private_search", "page_fetch",
            "extract", "grounding", "screener_resolution",
        }.issubset(set(tracked_stages)))
        self.assertEqual(tracked_stages.count("extract"), 2)

    @patch("deals.services.screener.ScreenerCompanyService.search_company", return_value={})
    def test_single_search_downgrades_unsupported_classification_to_unknown(self, _mock_screener_search):
        search_service = SearXNGProviderService()
        search_service.search_results = MagicMock(return_value=[
            {"title": "Peers", "snippet": "Blinkit and Dunzo compete with Zepto.", "url": "https://example.com/peers", "query": "single query"},
        ])
        llm_service = MagicMock()
        llm_service.execute_standard.return_value = {
            "response": json.dumps({"competitors": [
                {
                    "company_name": "Blinkit",
                    "company_type": "listed_public",
                    "classification_confidence": 0.99,
                    "exchange": "NSE",
                    "ticker": "BLINKIT",
                    "evidence_urls": ["https://invented.example/blinkit"],
                },
                {"company_name": "Dunzo", "company_type": "unknown", "evidence_urls": ["https://example.com/peers"]},
            ]}),
        }
        competitor_response = llm_service.execute_standard.return_value
        llm_service.execute_standard.side_effect = [
            {"response": json.dumps({
                "public_query": "India listed quick commerce peers NSE BSE",
                "private_query": '"Zepto" private competitors India',
                "inferred_category": "quick commerce",
            })},
            competitor_response,
            competitor_response,
        ]

        service = CompetitorWebResearchService(search_service=search_service, llm_service=llm_service)
        service._enrich_evidence = MagicMock(side_effect=lambda **kwargs: kwargs["results"])
        result = service.research(company_name="Zepto")

        self.assertEqual(search_service.search_results.call_count, 2)
        self.assertEqual(llm_service.execute_standard.call_count, 3)
        self.assertEqual([item["name"] for item in result["competitors"]], ["Blinkit", "Dunzo"])
        self.assertTrue(all(item["company_type"] == "unknown" for item in result["competitors"]))
        self.assertEqual(result["competitors"][1]["evidence_urls"], ["https://example.com/peers"])

    def test_page_extractor_keeps_article_content_and_removes_navigation(self):
        service = CompetitorWebResearchService(search_service=MagicMock(), llm_service=MagicMock())
        html = """
        <html><body><nav>Navigation should disappear</nav><article>
          <h1>Electric motorcycle competitors</h1>
          <p>Ultraviolette competes with Ather Energy, Revolt Motors, Oben Electric, and Tork Motors in India.</p>
          <script>ignoreMe()</script>
        </article></body></html>
        """

        extracted = service._extract_page_text(html)

        self.assertIn("Ather Energy", extracted)
        self.assertIn("Revolt Motors", extracted)
        self.assertNotIn("Navigation", extracted)
        self.assertNotIn("ignoreMe", extracted)

    def test_page_fetch_rejects_private_network_urls(self):
        service = CompetitorWebResearchService(search_service=MagicMock(), llm_service=MagicMock())

        self.assertFalse(service._is_safe_public_url("http://127.0.0.1/private"))
        self.assertFalse(service._is_safe_public_url("http://localhost/private"))

    def test_balances_ten_competitors_across_public_and_private(self):
        candidates = [
            *[{"name": f"Public {index}", "company_type": "listed_public"} for index in range(7)],
            *[{"name": f"Private {index}", "company_type": "private"} for index in range(7)],
        ]

        selected = CompetitorWebResearchService._balance_company_types(candidates, limit=10)

        self.assertEqual(len(selected), 10)
        self.assertGreaterEqual(sum(item["company_type"] == "listed_public" for item in selected), 4)
        self.assertGreaterEqual(sum(item["company_type"] == "private" for item in selected), 4)

    def test_public_discovery_query_is_target_specific(self):
        queries = CompetitorWebResearchService(
            search_service=MagicMock(),
            llm_service=MagicMock(),
        )._research_queries(
            company_name="Perfora",
            sector="Consumer",
            industry="Oral Care",
            location="India",
            business_summary="A multi-city brewpub chain serving craft beer and food.",
            instruction="",
        )

        self.assertNotIn('"Perfora"', queries["public"])
        self.assertIn("listed", queries["public"])
        self.assertIn("NSE BSE", queries["public"])
        self.assertIn("brewpub", queries["public"])
        self.assertIn("brewpub", queries["private"])

    @patch("deals.services.screener.ScreenerCompanyService.search_company", return_value={})
    def test_private_route_without_screener_match_is_retained_as_unlisted(self, _mock_search):
        confirmed = CompetitorWebResearchService._confirm_screener_listings([{
            "name": "Private Beauty Brand",
            "company_type": "unknown",
            "classification_confidence": 0.3,
            "discovery_route": "private",
        }])

        self.assertEqual(confirmed[0]["company_type"], "private")
        self.assertIn("private/unlisted", confirmed[0]["classification_source"])
        _mock_search.assert_not_called()

    @patch(
        "deals.services.screener.ScreenerCompanyService.search_company",
        side_effect=requests.exceptions.HTTPError("429 Too Many Requests"),
    )
    def test_public_classification_survives_transient_screener_failure(self, _mock_search):
        confirmed = CompetitorWebResearchService._confirm_screener_listings([{
            "name": "Listed Foods",
            "company_type": "listed_public",
            "classification_confidence": 0.9,
            "exchange": "NSE",
            "ticker": "LISTEDFOOD",
            "classification_source": "Evidence says Listed Foods trades on NSE as LISTEDFOOD.",
            "discovery_route": "public",
        }])

        self.assertEqual(confirmed[0]["company_type"], "listed_public")
        self.assertEqual(confirmed[0]["ticker"], "LISTEDFOOD")

    @patch("deals.services.screener.ScreenerCompanyService.search_company", return_value={})
    def test_grounded_public_company_survives_missing_screener_match(self, _mock_search):
        confirmed = CompetitorWebResearchService._confirm_screener_listings([{
            "name": "Consumer Brand Listed Ltd",
            "company_type": "listed_public",
            "classification_confidence": 0.9,
            "exchange": "NSE",
            "ticker": "CONSUMER",
            "classification_source": "Exchange evidence confirms the NSE listing.",
            "discovery_route": "public",
        }])

        self.assertEqual(confirmed[0]["company_type"], "listed_public")
        self.assertEqual(confirmed[0]["ticker"], "CONSUMER")
        self.assertEqual(confirmed[0]["screener_url"], "")
        self.assertIn("Screener name and URL resolution found no match", confirmed[0]["classification_source"])

    def test_grounding_excludes_target_legal_name_alias(self):
        service = CompetitorWebResearchService(search_service=MagicMock(), llm_service=MagicMock())
        evidence = [{
            "title": "Honasa Consumer Limited Mamaearth",
            "snippet": "Honasa Consumer Limited operates the Mamaearth brand.",
            "url": "https://example.com/honasa",
        }]

        grounded = service._ground_candidates(
            [{
                "name": "Honasa Consumer Limited (Mamaearth)",
                "company_type": "unknown",
                "evidence_urls": ["https://example.com/honasa"],
            }],
            evidence_results=evidence,
            target_company_name="Mamaearth",
        )

        self.assertEqual(grounded, [])


class ScreenerUrlResolutionTests(SimpleTestCase):
    @patch("deals.services.screener.requests.get")
    def test_direct_company_search_confirms_exact_listed_entity(self, mock_get):
        response = MagicMock()
        response.json.return_value = [{
            "id": 1350,
            "name": "Hindustan Unilever Ltd",
            "url": "/company/HINDUNILVR/consolidated/",
        }]
        mock_get.return_value = response

        result = ScreenerCompanyService().search_company("Hindustan Unilever Limited")

        self.assertEqual(result["ticker"], "HINDUNILVR")
        self.assertEqual(
            result["screener_url"],
            "https://www.screener.in/company/HINDUNILVR/consolidated/",
        )

    @patch("deals.services.screener.requests.get")
    def test_direct_company_search_rejects_ambiguous_single_word_match(self, mock_get):
        response = MagicMock()
        response.json.return_value = [{
            "id": 123,
            "name": "Himalaya Food International Ltd",
            "url": "/company/526899/",
        }]
        mock_get.return_value = response

        result = ScreenerCompanyService().search_company("Himalaya")

        self.assertEqual(result, {})

    @patch("deals.services.screener.requests.get")
    def test_direct_company_search_uses_short_alias_fallback(self, mock_get):
        empty_response = MagicMock()
        empty_response.json.return_value = []
        matched_response = MagicMock()
        matched_response.json.return_value = [{
            "id": 685,
            "name": "Colgate-Palmolive (India) Ltd",
            "url": "/company/COLPAL/",
        }]
        mock_get.side_effect = [empty_response, matched_response]

        result = ScreenerCompanyService().search_company("Colgate-Palmolive India")

        self.assertEqual(result["ticker"], "COLPAL")
        self.assertEqual(mock_get.call_args_list[1].kwargs["params"]["q"], "Colgate")

    @patch("deals.services.screener.requests.get")
    def test_direct_company_search_resolves_known_listed_brand_legal_name(self, mock_get):
        empty_response = MagicMock()
        empty_response.json.return_value = []
        matched_response = MagicMock()
        matched_response.json.return_value = [{
            "id": 1277758,
            "name": "FSN E-Commerce Ventures Ltd",
            "url": "/company/NYKAA/consolidated/",
        }]
        mock_get.side_effect = [empty_response, matched_response]

        result = ScreenerCompanyService().search_company("Nykaa")

        self.assertEqual(result["ticker"], "NYKAA")
        self.assertEqual(
            result["screener_url"],
            "https://www.screener.in/company/NYKAA/consolidated/",
        )
        self.assertEqual(
            mock_get.call_args_list[1].kwargs["params"]["q"],
            "FSN E-Commerce Ventures",
        )

    @patch("deals.services.screener.requests.get")
    def test_company_search_uses_grounded_url_resolver_when_names_differ(self, mock_get):
        response = MagicMock()
        response.json.return_value = []
        mock_get.return_value = response
        service = ScreenerCompanyService()
        service.resolve_screener_url = MagicMock(return_value={
            "company_name": "Legal Listed Entity Ltd",
            "ticker": "LEGAL",
            "exchange": "NSE",
            "screener_url": "https://screener.in/company/LEGAL/consolidated/?ref=search",
        })

        result = service.search_company(
            "Consumer Brand",
            ticker="LEGAL",
            exchange="NSE",
            resolve_fallback=True,
        )

        self.assertEqual(result["company_name"], "Legal Listed Entity Ltd")
        self.assertEqual(result["ticker"], "LEGAL")
        self.assertEqual(
            result["screener_url"],
            "https://www.screener.in/company/LEGAL/consolidated/",
        )

    def test_normalizes_only_official_screener_company_urls(self):
        self.assertEqual(
            _normalize_screener_url("https://screener.in/company/M&M/consolidated/?utm_source=test#top"),
            "https://www.screener.in/company/M&M/consolidated/",
        )
        self.assertEqual(_normalize_screener_url("http://www.screener.in/company/PEER/"), "")
        self.assertEqual(_normalize_screener_url("https://example.com/company/PEER/"), "")
        self.assertEqual(_normalize_screener_url("https://www.screener.in/screens/1/"), "")
        self.assertEqual(_normalize_screener_url("https://www.screener.in:bad/company/PEER/"), "")

    def test_conflicting_screener_url_and_ticker_are_rejected_before_fetch(self):
        service = ScreenerCompanyService()
        with patch.object(service, "fetch_screener_direct_snapshot") as direct:
            with self.assertRaisesRegex(ValueError, "different companies"):
                service.fetch_public_company_snapshot("Infosys", ticker="INFY",
                    screener_url="https://www.screener.in/company/TCS/consolidated/")
        direct.assert_not_called()

    def test_exact_name_uses_direct_screener_lookup_without_model(self):
        service = ScreenerCompanyService()
        service.search_company = MagicMock(return_value={"company_name": "Infosys Ltd", "ticker": "INFY"})
        service.fetch_screener_direct_snapshot = MagicMock(
            return_value={"is_listed": True, "company_name": "Infosys Ltd", "ticker": "INFY"})
        service.resolve_screener_url = MagicMock()
        self.assertEqual(service.fetch_public_company_snapshot("Infosys")["ticker"], "INFY")
        service.resolve_screener_url.assert_not_called()

    def test_supplied_url_is_fetched_without_search_resolution(self):
        service = ScreenerCompanyService()
        service.fetch_screener_direct_snapshot = MagicMock(return_value={
            "is_listed": True,
            "company_name": "Peer Ltd",
        })
        service.resolve_screener_url = MagicMock()

        result = service.fetch_public_company_snapshot(
            "Peer",
            ticker="PEER",
            exchange="NSE",
            screener_url="https://screener.in/company/PEER/?utm_source=discovery",
        )

        self.assertTrue(result["is_listed"])
        service.fetch_screener_direct_snapshot.assert_called_once_with(
            ticker="PEER",
            screener_url="https://www.screener.in/company/PEER/",
        )
        service.resolve_screener_url.assert_not_called()

    def test_ticker_is_fetched_without_search_when_no_url_is_supplied(self):
        service = ScreenerCompanyService()
        service.fetch_screener_direct_snapshot = MagicMock(return_value={
            "is_listed": True,
            "company_name": "Peer Ltd",
        })
        service.resolve_screener_url = MagicMock()

        result = service.fetch_public_company_snapshot("Peer", ticker="PEER", exchange="NSE")

        self.assertTrue(result["is_listed"])
        service.fetch_screener_direct_snapshot.assert_called_once_with(ticker="PEER")
        service.resolve_screener_url.assert_not_called()

    def test_search_resolution_runs_once_only_after_direct_fetch_fails(self):
        service = ScreenerCompanyService()
        service.fetch_screener_direct_snapshot = MagicMock(side_effect=[
            {},
            {"is_listed": True, "company_name": "Resolved Peer Ltd"},
        ])
        service.resolve_screener_url = MagicMock(return_value={
            "ticker": "RESOLVED",
            "exchange": "NSE",
            "screener_url": "https://www.screener.in/company/RESOLVED/",
        })

        result = service.fetch_public_company_snapshot("Peer", ticker="PEER", exchange="NSE")

        self.assertTrue(result["is_listed"])
        service.resolve_screener_url.assert_called_once_with("Peer", ticker="PEER", exchange="NSE")
        self.assertEqual(service.fetch_screener_direct_snapshot.call_count, 2)
        service.fetch_screener_direct_snapshot.assert_any_call(ticker="PEER")
        service.fetch_screener_direct_snapshot.assert_any_call(
            ticker="RESOLVED",
            screener_url="https://www.screener.in/company/RESOLVED/",
        )

    def test_search_result_does_not_refetch_an_already_attempted_ticker_url(self):
        service = ScreenerCompanyService()
        service.fetch_screener_direct_snapshot = MagicMock(return_value={})
        service.resolve_screener_url = MagicMock(return_value={
            "ticker": "PEER",
            "exchange": "NSE",
            "screener_url": "https://www.screener.in/company/PEER/consolidated/",
        })

        result = service.fetch_public_company_snapshot("Peer", ticker="PEER", exchange="NSE")

        self.assertFalse(result["is_listed"])
        service.resolve_screener_url.assert_called_once()
        service.fetch_screener_direct_snapshot.assert_called_once_with(ticker="PEER")


class CompetitorSearchPipelineTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        from ai_orchestrator.services.pipeline_registry import PipelineRegistryService

        PipelineRegistryService.sync_legacy_defaults()

    def test_screener_parser_selects_current_peer_by_ticker_not_first_peer(self):
        html = """
        <html>
          <head><title>Honasa Consumer Ltd - Screener</title></head>
          <body>
            <h1>Honasa Consumer Ltd</h1>
            <ul id="top-ratios">
              <li><span class="name">Market Cap</span><span class="number">15,192.44</span></li>
            </ul>
            <section id="profit-loss">
              <table>
                <tr><th></th><th>Mar 2026</th></tr>
                <tr><td>Sales</td><td>2,392</td></tr>
                <tr><td>Operating Profit</td><td>236</td></tr>
              </table>
            </section>
          </body>
        </html>
        """
        peers = [
            {
                "company": "Godrej Consumer",
                "url": "/company/GODREJCP/consolidated/",
                "mar_cap_rs_cr": 106775.23,
            },
            {
                "company": "Honasa Consumer",
                "url": "/company/HONASA/consolidated/",
                "mar_cap_rs_cr": 15192.44,
            },
        ]

        snapshot = ScreenerCompanyService().parse_screener_html(
            html,
            url="https://www.screener.in/company/HONASA/consolidated/",
            fallback_ticker="HONASA",
            endpoint_peers=peers,
        )

        self.assertEqual(snapshot["market_cap"], 15192.44)
        self.assertIsNone(snapshot["trading_comps"]["ev"])
        self.assertEqual(snapshot["trading_comps"]["equity_value"], 15192.44)
        self.assertIsNone(snapshot["trading_comps"]["ev_sales"])

    @patch("deals.tasks.EmbeddingService")
    @patch("ai_orchestrator.services.llm_providers.VLLMProviderService")
    @patch(
        "ai_orchestrator.services.search_provider.SearXNGProviderService.search_many",
        return_value=[{
            "title": "Acme raised growth capital",
            "snippet": "Acme Commerce announced a new funding round.",
            "published_date": "2026-01-15",
            "url": "https://example.com/acme-funding",
            "engine": "test",
            "query": "Acme public news latest",
        }],
    )
    def test_company_news_search_persists_dated_memo_document(self, mock_search, mock_provider, mock_embedding_service):
        deal = Deal.objects.create(
            title="Acme Commerce",
            sector="Consumer",
            industry="Ecommerce",
            city="Bengaluru",
            country="India",
            deal_summary="Online commerce platform.",
        )
        provider = mock_provider.return_value
        provider.execute_standard.return_value = {
            "response": json.dumps({
                "overview": "Acme has recent public-domain diligence news.",
                "executive_summary": "Acme has recent public-domain diligence news.",
                "news_cards": [{
                    "title": "Acme raised growth capital",
                    "date": "2026-01-15",
                    "summary": "Acme announced a new funding round.",
                    "evidence_quote": "Acme Commerce announced a new funding round.",
                    "category": "funding",
                    "sentiment": "green",
                    "source": "Example News",
                    "url": "https://example.com/acme-funding",
                }],
                "funding": [],
                "litigation": [],
                "patents": [],
                "founders": [],
                "awards": [],
                "red_flags": [],
                "green_flags": [{
                    "title": "Acme won an award",
                    "date": "2026-02-01",
                    "summary": "Acme received industry recognition.",
                    "source": "Example Awards",
                    "url": "https://example.com/acme-award",
                }],
                "other": [],
                "sources": [{
                    "title": "Funding report",
                    "publisher": "Example News",
                    "date": "2026-01-15",
                    "url": "https://example.com/acme-funding",
                }],
            })
        }
        mock_embedding_service.return_value.vectorize_document.return_value = True

        first = fetch_company_news_async_task(str(deal.id))
        second = fetch_company_news_async_task(str(deal.id), instruction="founder updates", existing_news=[{
            "title": "Injected finding", "summary": "Unverified client claim", "url": "https://injected.example/story",
        }])

        prompt = provider.execute_standard.call_args.args[0]["prompt"].lower()
        self.assertIn("web search", prompt)
        self.assertIn("funding", prompt)
        self.assertIn("litigation", prompt)
        self.assertIn("founder", prompt)
        self.assertIn("awards", prompt)
        self.assertIn("red/green flags", prompt)
        self.assertIn("at most 5 news_cards", prompt)
        self.assertEqual(provider.execute_standard.call_args.args[0]["options"]["max_tokens"], 4000)
        self.assertEqual(mock_search.call_count, 4)

        docs = DealDocument.objects.filter(deal=deal, title__startswith="Public Domain News Research").order_by("created_at")
        self.assertEqual(docs.count(), 2)
        self.assertEqual(docs.first().document_type, "Memo")
        self.assertIn("Acme raised growth capital", docs.first().normalized_text)
        self.assertEqual(mock_embedding_service.return_value.vectorize_document.call_count, 2)
        self.assertEqual(first["counts"]["green_flags"], 1)
        self.assertEqual(first["news_cards"][0]["title"], "Acme raised growth capital")
        self.assertEqual(first["news_cards"][0]["date"], "2026-01-15")
        self.assertEqual(first["news_cards"][0]["date_source"], "search_result_publication_metadata")
        self.assertEqual(docs.first().source_map_json["news_cards"][0]["published_date_raw"], "2026-01-15")
        self.assertTrue(docs.first().source_map_json["news_cards"][0]["retrieved_at"])
        self.assertNotIn("Injected finding", second["response"])
        self.assertNotIn("Acme won an award", first["response"])
        self.assertIn("Acme Commerce", mock_search.call_args_list[-2].args[0][-1])
        self.assertEqual(second["document"]["title"], docs.last().title)
        self.assertEqual(
            docs.last().source_map_json["ledger_insights"]["industry_context"],
            "Acme raised growth capital: Acme announced a new funding round. (https://example.com/acme-funding)",
        )
        tracked_stages = set(
            AIAuditLog.objects.filter(pipeline__key="public_news_research")
            .values_list("pipeline_stage__key", flat=True)
        )
        self.assertTrue({
            "web_search", "synthesis", "ground_cards", "persist_memo", "embed_memo",
        }.issubset(tracked_stages))

        deal.latest_news_source_map = docs.last().source_map_json
        ledger_data = DealListSerializer(deal).data
        self.assertEqual(
            ledger_data["pipeline_insights"]["industry_context"],
            "Acme raised growth capital: Acme announced a new funding round. (https://example.com/acme-funding)",
        )

    @patch("deals.tasks.EmbeddingService")
    @patch("ai_orchestrator.services.llm_providers.VLLMProviderService")
    @patch(
        "ai_orchestrator.services.search_provider.SearXNGProviderService.search_many",
        return_value=[{
            "title": "Dil (1990 film)",
            "snippet": "A Bollywood film starring Aamir Khan and Madhuri Dixit.",
            "url": "https://example.com/dil-film",
            "engine": "test",
            "query": "Dil Foods company news",
        }],
    )
    def test_company_news_exposes_warning_when_search_evidence_is_irrelevant(
        self, mock_search, mock_provider, mock_embedding_service
    ):
        deal = Deal.objects.create(
            title="Dil Foods",
            sector="Consumer",
            industry="Food Processing",
            country="India",
        )
        explanation = (
            "The search results only describe a Bollywood film and contain no "
            "corporate information for Dil Foods."
        )
        mock_provider.return_value.execute_standard.return_value = {
            "response": json.dumps({
                "overview": "No information available for Dil Foods.",
                "executive_summary": explanation,
                "news_cards": [],
                "sources": [],
            })
        }
        mock_embedding_service.return_value.vectorize_document.return_value = True

        result = fetch_company_news_async_task(str(deal.id))

        self.assertEqual(result["news_cards"], [])
        self.assertEqual(len(result["warnings"]), 2)
        self.assertIn("No grounded company news cards", result["warnings"][-1])
        self.assertNotIn(explanation, result["overview"])
        document = DealDocument.objects.get(id=result["document"]["id"])
        self.assertEqual(document.source_map_json["warnings"], result["warnings"])

    @patch("deals.services.competitor_web_research.CompetitorWebResearchService.research")
    def test_initial_competitor_search_classifies_public_and_private_candidates(self, mock_research):
        deal = Deal.objects.create(
            title="Acme Commerce",
            sector="Consumer",
            industry="Ecommerce",
            city="Bengaluru",
            country="India",
            deal_summary="Online commerce platform.",
        )
        mock_research.return_value = {
            "response": "Verified competitor research",
            "competitors": [{
                "name": "Peer Commerce",
                "notes": "Direct category peer",
                "cin": "",
                "company_type": "listed_public",
                "classification_confidence": 0.9,
                "exchange": "NSE",
                "ticker": "PEER",
                "screener_url": "https://www.screener.in/company/PEER/",
                "classification_source": "Listed on NSE",
                "evidence_urls": ["https://example.com/peer-listing"],
            }],
        }

        result = fetch_competitors_async_task(str(deal.id))

        self.assertEqual(result["competitors"][0]["name"], "Peer Commerce")
        self.assertEqual(result["competitors"][0]["company_type"], "listed_public")
        self.assertEqual(result["competitors"][0]["ticker"], "PEER")
        self.assertEqual(result["competitors"][0]["exchange"], "NSE")
        self.assertEqual(result["competitors"][0]["evidence_urls"], ["https://example.com/peer-listing"])
        self.assertIn("https://example.com/peer-listing", result["response"])
        self.assertNotIn("CIN:", result["response"])
        deal.refresh_from_db()
        self.assertEqual(
            [item["name"] for item in deal.competitor_candidates],
            ["Peer Commerce"],
        )
        persist_log = AIAuditLog.objects.get(
            pipeline__key="competitor_research",
            pipeline_stage__key="persist_candidates",
        )
        self.assertEqual(persist_log.status, "COMPLETED")
        self.assertEqual(persist_log.parsed_json["public"], 1)
        mock_research.assert_called_once()

    def test_competitor_parser_accepts_nested_grouped_public_private_payloads(self):
        payload = {
            "data": {
                "public_competitors": [
                    {
                        "competitor_name": "Titan Company",
                        "listing_status": "publicly listed",
                        "stock_symbol": "TITAN",
                        "stock_exchange": "NSE",
                        "competition_rationale": "Jewellery and watches peer",
                    }
                ],
                "private_competitors": [
                    {
                        "peer_name": "Wakefit",
                        "public_private_status": "privately held",
                        "why_competitor": "Consumer brand peer",
                    }
                ],
            }
        }

        competitors = competitor_names_from_payload(payload, limit=10, include_cin=False)

        self.assertEqual([item["name"] for item in competitors], ["Titan Company", "Wakefit"])
        self.assertEqual(competitors[0]["company_type"], "listed_public")
        self.assertEqual(competitors[0]["ticker"], "TITAN")
        self.assertEqual(competitors[0]["exchange"], "NSE")
        self.assertEqual(competitors[1]["company_type"], "private")

    @patch("deals.services.competitor_web_research.CompetitorWebResearchService.research")
    def test_initial_competitor_search_parses_nested_grouped_response(self, mock_research):
        deal = Deal.objects.create(
            title="Acme Commerce",
            sector="Consumer",
            industry="Ecommerce",
            city="Bengaluru",
            country="India",
            deal_summary="Online commerce platform.",
        )
        mock_research.return_value = {
            "response": "Grounded research",
            "competitors": [
                {"name": "Listed Peer", "company_type": "listed_public", "ticker": "LISTED", "exchange": "NSE"},
                {"name": "Private Peer", "company_type": "private", "ticker": "", "exchange": ""},
            ],
        }

        result = fetch_competitors_async_task(str(deal.id))

        self.assertNotIn("error", result)
        self.assertEqual([item["name"] for item in result["competitors"]], ["Listed Peer", "Private Peer"])
        self.assertEqual(result["competitors"][0]["company_type"], "listed_public")
        self.assertEqual(result["competitors"][1]["company_type"], "private")

    @patch("deals.tasks.EmbeddingService")
    @patch("deals.services.screener.EmbeddingService")
    def test_public_competitor_routes_to_screener_profile(self, mock_embedding_service, mock_task_embedding_service):
        deal = Deal.objects.create(
            title="Acme Commerce",
            sector="Consumer",
            industry="Ecommerce",
            city="Bengaluru",
            country="India",
        )
        mock_task_embedding_service.return_value.is_embedding_available.return_value = True
        mock_embedding_service.return_value.chunk_and_embed.return_value = True

        with patch(
            "deals.services.screener.ScreenerCompanyService.fetch_screener_direct_snapshot",
            return_value={
                "is_listed": True,
                "company_name": "Peer Commerce Ltd",
                "registered_name": "Peer Commerce Limited",
                "ticker": "PEER",
                "exchange": "NSE",
                "screener_url": "https://www.screener.in/company/PEER/",
                "industry": "Retail",
                "sector": "E-Commerce",
                "market_cap": 1111.25,
                "current_price": 100.0,
                "stock_pe": 25.0,
                "trading_comps": {
                    "date": "2026-07-01",
                    "company": "Peer Commerce Ltd",
                    "investor": "Listed",
                    "fy": "FY24",
                    "equity_value": 1111.25,
                    "ev": None,
                    "sales": 500.0,
                    "ev_sales": None,
                    "ebitda": 80.0,
                    "ev_ebitda": None,
                    "source": "Screener direct",
                },
                "profit_loss": [{"fy": "FY24", "sales": 500.0, "operating_profit": 80.0, "net_profit": 50.0}],
                "balance_sheet": [{"fy": "FY24", "total_assets": 900.0, "borrowings": 100.0}],
                "cash_flow": [{"fy": "FY24", "cash_from_operations": 70.0, "net_cash_flow": 20.0}],
                "quarterly_financials": [{"fy": "Mar 2024", "sales": 120.0, "net_profit": 12.0}],
                "summary": "Screener public-market profile parsed directly for Peer Commerce Ltd.",
                "sources": [{"title": "Screener", "url": "https://www.screener.in/company/PEER/"}],
            },
        ) as mock_snapshot:
            result = enrich_competitors_vi_async_task(
                str(deal.id),
                competitors=[{
                    "name": "Peer Commerce",
                    "company_type": "listed_public",
                    "exchange": "NSE",
                    "ticker": "PEER",
                    "screener_url": "https://www.screener.in/company/PEER/",
                    "notes": "Public ecommerce peer",
                }],
            )

        self.assertEqual(result["status"], "SUCCESS")
        mock_snapshot.assert_called_once_with(
            ticker="PEER",
            screener_url="https://www.screener.in/company/PEER/",
        )
        enrichment = result["vi_enrichment"]
        self.assertEqual(enrichment["steps"]["screener_fetch"]["enriched"][0]["ticker"], "PEER")
        self.assertEqual(enrichment["steps"]["vi_fetch"]["enriched"], [])
        profile = VentureIntelligenceCompanyProfile.objects.get(ticker="PEER")
        self.assertEqual(profile.data_source, "screener")
        self.assertEqual(profile.company_type, "listed_public")
        self.assertEqual(profile.market_cap, "1111.25")
        pl = profile.financial_statements.get(statement_type="profit_loss", fy="FY24")
        self.assertEqual(pl.fin_type, "Consolidated")
        self.assertEqual(pl.data["revenue"], 500.0)
        self.assertEqual(pl.data["ebitda"], 80.0)
        self.assertEqual(pl.data["pat"], 50.0)
        self.assertEqual(pl.data["equity_value"], 1111.25)
        self.assertIsNone(pl.data["ev"])
        self.assertEqual(pl.data["sales"], 500.0)
        self.assertIsNone(pl.data["ev_sales"])
        self.assertIsNone(pl.data["ev_ebitda"])
        self.assertEqual(profile.public_market_snapshot["trading_comps"]["investor"], "Listed")
        self.assertEqual(profile.public_market_snapshot["trading_comps"]["equity_value"], 1111.25)
        self.assertIsNone(profile.public_market_snapshot["trading_comps"]["ev"])
        self.assertEqual(profile.financial_statements.filter(statement_type="balance_sheet").count(), 1)
        self.assertEqual(profile.financial_statements.filter(statement_type="cash_flow").count(), 1)
        self.assertEqual(profile.financial_statements.filter(statement_type="screener_quarterly").count(), 1)
        self.assertEqual(mock_embedding_service.return_value.chunk_and_embed.call_count, 1)

    @patch("deals.tasks.EmbeddingService")
    @patch("deals.services.screener.ScreenerCompanyService.fetch_screener_direct_snapshot")
    def test_competitor_enrichment_skips_embedding_when_provider_unavailable(self, mock_snapshot, mock_task_embedding_service):
        deal = Deal.objects.create(
            title="Acme Commerce",
            sector="Consumer",
            industry="Ecommerce",
            city="Bengaluru",
            country="India",
        )
        mock_task_embedding_service.return_value.is_embedding_available.return_value = False
        mock_task_embedding_service.return_value._last_embedding_error = "connection refused"
        mock_snapshot.return_value = {
            "is_listed": True,
            "company_name": "Peer Commerce Ltd",
            "ticker": "PEER",
            "exchange": "NSE",
            "market_cap": 1111.25,
            "trading_comps": {
                "company": "Peer Commerce Ltd",
                "fy": "FY24",
                "equity_value": 1111.25,
                "sales": 500.0,
                "ebitda": 80.0,
            },
            "profit_loss": [{"fy": "FY24", "sales": 500.0, "operating_profit": 80.0}],
        }

        result = enrich_competitors_vi_async_task(
            str(deal.id),
            competitors=[{
                "name": "Peer Commerce",
                "company_type": "listed_public",
                "exchange": "NSE",
                "ticker": "PEER",
            }],
        )

        self.assertEqual(result["status"], "SUCCESS")
        embedding = result["vi_enrichment"]["steps"]["embedding"]
        self.assertEqual(embedding["status"], "skipped_unavailable")
        self.assertEqual(embedding["reason"], "connection refused")


class DealLedgerBankerBankTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="ledger-user", password="test")
        self.client = APIClient()
        self.client.force_authenticate(self.user)
        alpha_bank = Bank.objects.create(name="Alpha Capital")
        zeta_bank = Bank.objects.create(name="Zeta Advisory")
        alpha_banker = Contact.objects.create(name="Aarav Banker", bank=alpha_bank)
        zeta_banker = Contact.objects.create(name="Zoya Banker", bank=zeta_bank)
        Deal.objects.create(title="Alpha Deal", bank=alpha_bank, primary_contact=alpha_banker)
        Deal.objects.create(title="Zeta Deal", bank=zeta_bank, primary_contact=zeta_banker)

    def test_ledger_filters_by_banker_and_bank_names(self):
        banker_response = self.client.get(reverse("deal-list"), {"banker_name": "aarav"})
        bank_response = self.client.get(reverse("deal-list"), {"bank_name": "zeta"})

        self.assertEqual(banker_response.status_code, 200)
        self.assertEqual([row["title"] for row in banker_response.data["results"]], ["Alpha Deal"])
        self.assertEqual(bank_response.status_code, 200)
        self.assertEqual([row["title"] for row in bank_response.data["results"]], ["Zeta Deal"])
        self.assertEqual(banker_response.data["results"][0]["primary_contact_name"], "Aarav Banker")
        self.assertEqual(bank_response.data["results"][0]["bank_name"], "Zeta Advisory")

    def test_ledger_sorts_by_banker_and_bank_names(self):
        by_banker = self.client.get(reverse("deal-list"), {"ordering": "primary_contact__name"})
        by_bank_desc = self.client.get(reverse("deal-list"), {"ordering": "-bank__name"})

        self.assertEqual([row["title"] for row in by_banker.data["results"]], ["Alpha Deal", "Zeta Deal"])
        self.assertEqual([row["title"] for row in by_bank_desc.data["results"]], ["Zeta Deal", "Alpha Deal"])


class DealAnalysisMappingTests(TestCase):
    def setUp(self):
        self.analysis_json = {
            "deal_model_data": {
                "title": "Acme Finance",
                "industry": "NBFC",
                "sector": "Fintech",
                "funding_ask": "125",
                "funding_ask_for": "Growth capital",
                "priority": "High",
                "city": "Mumbai",
                "state": "Maharashtra",
                "country": "India",
                "themes": ["Digital Lending", "Embedded Finance", "", 42],
            },
            "metadata": {
                "ambiguous_points": [
                    "Customer concentration needs verification",
                    "Unit economics depend on channel mix",
                ]
            },
            "analyst_report": "Structured summary from AI",
            "thinking": "Reasoning trace",
        }

    def test_apply_analysis_to_deal_backfills_canonical_fields(self):
        deal = Deal.objects.create()

        DealCreationService.apply_analysis_to_deal(deal, self.analysis_json)

        deal.refresh_from_db()
        self.assertFalse(deal.title)
        self.assertEqual(deal.industry, "NBFC")
        self.assertEqual(deal.sector, "Fintech")
        self.assertEqual(deal.funding_ask, "125")
        self.assertEqual(deal.funding_ask_for, "Growth capital")
        self.assertEqual(deal.priority, "Medium")
        self.assertEqual(deal.city, "Mumbai")
        self.assertEqual(deal.state, "Maharashtra")
        self.assertEqual(deal.country, "India")
        self.assertEqual(deal.deal_summary, "Structured summary from AI")
        self.assertEqual(deal.themes, ["Digital Lending", "Embedded Finance"])

    def test_apply_analysis_to_deal_preserves_explicit_values(self):
        deal = Deal.objects.create(
            title="Manual Title",
            priority="Medium",
            funding_ask="80",
            themes=["Existing Theme"],
        )

        DealCreationService.apply_analysis_to_deal(deal, self.analysis_json)

        deal.refresh_from_db()
        self.assertEqual(deal.title, "Manual Title")
        self.assertEqual(deal.priority, "Medium")
        self.assertEqual(deal.funding_ask, "80")
        self.assertEqual(deal.themes, ["Existing Theme"])
        self.assertEqual(deal.industry, "NBFC")
        self.assertEqual(deal.city, "Mumbai")

    def test_apply_analysis_to_deal_never_overwrites_title_even_with_overwrite(self):
        deal = Deal.objects.create(title="Canonical Title")

        DealCreationService.apply_analysis_to_deal(deal, self.analysis_json, overwrite=True)

        deal.refresh_from_db()
        self.assertEqual(deal.title, "Canonical Title")
        self.assertEqual(deal.industry, "NBFC")

    def test_process_deal_creation_creates_analysis_and_maps_ambiguities(self):
        deal = Deal.objects.create()

        DealCreationService.process_deal_creation(
            deal,
            {"analysis_json": self.analysis_json},
        )

        deal.refresh_from_db()
        analysis = deal.latest_analysis
        self.assertIsNotNone(analysis)
        self.assertEqual(analysis.analysis_kind, AnalysisKind.INITIAL)
        self.assertEqual(analysis.thinking, "Reasoning trace")
        self.assertEqual(
            analysis.ambiguities,
            [
                "Customer concentration needs verification",
                "Unit economics depend on channel mix",
            ],
        )
        self.assertEqual(deal.funding_ask, "125")
        self.assertEqual(deal.themes, ["Digital Lending", "Embedded Finance"])
        self.assertEqual(
            deal.ambiguities,
            [
                "Customer concentration needs verification",
                "Unit economics depend on channel mix",
            ],
        )

    def test_normalize_analysis_payload_preserves_document_evidence_in_canonical_snapshot(self):
        normalized = DealCreationService.normalize_analysis_payload(
            {
                "deal_model_data": {"title": "Acme Finance"},
                "analyst_report": "Report body",
                "document_evidence": [{"document_name": "Deck.pdf"}],
                "metadata": {"ambiguous_points": ["Check margin bridge"]},
            },
            analysis_kind=AnalysisKind.INITIAL,
            documents_analyzed=["Deck.pdf"],
            analysis_input_files=[{"file_id": "file-1", "file_name": "Deck.pdf"}],
            failed_files=[],
        )

        self.assertEqual(normalized["document_evidence"], [{"document_name": "Deck.pdf"}])
        self.assertEqual(
            normalized["canonical_snapshot"]["document_evidence"],
            [{"document_name": "Deck.pdf"}],
        )
        self.assertEqual(normalized["metadata"]["documents_analyzed"], ["Deck.pdf"])

    def test_detail_serializer_includes_latest_analysis_fields(self):
        deal = Deal.objects.create(title="Acme Finance")

        DealCreationService.process_deal_creation(
            deal,
            {"analysis_json": self.analysis_json},
        )

        serialized = DealDetailSerializer(instance=deal).data

        self.assertEqual(serialized["thinking"], "Reasoning trace")
        self.assertEqual(serialized["initial_analysis"]["kind"], "initial")
        self.assertEqual(serialized["current_analysis"]["canonical_snapshot"]["analyst_report"], "Structured summary from AI")
        self.assertEqual(
            serialized["ambiguities"],
            [
                "Customer concentration needs verification",
                "Unit economics depend on channel mix",
            ],
        )
        self.assertEqual(serialized["analysis_json"]["metadata"]["ambiguous_points"][0], "Customer concentration needs verification")
        self.assertEqual(serialized["analysis_history"][0]["ambiguities"][1], "Unit economics depend on channel mix")

    def test_detail_serializer_returns_empty_ambiguities_without_analysis(self):
        deal = Deal.objects.create(title="No Analysis Yet")

        serialized = DealDetailSerializer(instance=deal).data

        self.assertEqual(serialized["ambiguities"], [])
        self.assertEqual(serialized["analysis_json"], {})
        self.assertEqual(serialized["analysis_history"], [])

    def test_detail_serializer_includes_persisted_file_tree_for_folder_backed_deal(self):
        deal = Deal.objects.create(
            title="Folder Backed Deal",
            source_onedrive_id="folder-123",
            source_drive_id="drive-xyz",
        )
        AIAuditLog.objects.create(
            source_type="onedrive_folder",
            source_id="folder-123",
            context_label="Folder: Backed",
            model_used="qwen3.5:latest",
            system_prompt="Traversal complete",
            user_prompt="Analyze folder",
            status="COMPLETED",
            is_success=True,
            source_metadata={
                "drive_id": "drive-xyz",
                "folder_id": "folder-123",
                "file_tree": [
                    {"id": "file-1", "name": "Deck.pdf", "path": "Investment/Deck.pdf"},
                ],
            },
        )

        serialized = DealDetailSerializer(instance=deal).data

        self.assertEqual(serialized["file_tree"][0]["name"], "Deck.pdf")
        self.assertEqual(serialized["file_tree"][0]["path"], "Investment/Deck.pdf")


class DealStatusSerializerTests(TestCase):
    def test_serializer_create_persists_canonical_deal_status(self):
        serializer = DealSerializer(data={
            "title": "Canonical Create",
            "deal_status": "Semi Interesting",
        })

        self.assertTrue(serializer.is_valid(), serializer.errors)
        deal = serializer.save()

        self.assertEqual(deal.deal_status, "Semi Interesting")

    def test_serializer_update_changes_deal_status(self):
        deal = Deal.objects.create(
            title="Canonical Update",
            deal_status="New",
        )
        serializer = DealSerializer(
            instance=deal,
            data={"deal_status": "Interesting"},
            partial=True,
        )

        self.assertTrue(serializer.is_valid(), serializer.errors)
        updated = serializer.save()

        self.assertEqual(updated.deal_status, "Interesting")

    def test_deal_serializer_sets_primary_contact_bank_and_additional_contacts(self):
        bank = Bank.objects.create(name="Axis Capital")
        primary_contact = Contact.objects.create(name="Primary Banker", bank=bank)
        secondary_contact = Contact.objects.create(name="Secondary Banker")
        serializer = DealSerializer(data={
            "title": "Linked Deal",
            "primary_contact": str(primary_contact.id),
            "additional_contacts": [str(secondary_contact.id)],
        })

        self.assertTrue(serializer.is_valid(), serializer.errors)
        deal = serializer.save()

        self.assertEqual(deal.primary_contact_id, primary_contact.id)
        self.assertEqual(deal.bank_id, bank.id)
        self.assertEqual(list(deal.additional_contacts.values_list("id", flat=True)), [secondary_contact.id])
        self.assertEqual(deal.other_contacts, [str(secondary_contact.id)])
    def test_contact_serializer_updates_linked_deals_bidirectionally(self):
        bank = Bank.objects.create(name="Avendus")
        contact = Contact.objects.create(name="Banker", bank=bank)
        deal_primary = Deal.objects.create(title="Primary Deal")
        deal_additional = Deal.objects.create(title="Additional Deal")

        serializer = ContactSerializer(
            instance=contact,
            data={
                "bank": str(bank.id),
                "linked_deals_payload": [
                    {"deal_id": str(deal_primary.id), "is_primary": True},
                    {"deal_id": str(deal_additional.id), "is_primary": False},
                ],
            },
            partial=True,
        )

        self.assertTrue(serializer.is_valid(), serializer.errors)
        serializer.save()

        deal_primary.refresh_from_db()
        deal_additional.refresh_from_db()
        self.assertEqual(deal_primary.primary_contact_id, contact.id)
        self.assertEqual(deal_primary.bank_id, bank.id)
        self.assertTrue(deal_additional.additional_contacts.filter(id=contact.id).exists())

    def test_sync_contact_deal_links_removes_unselected_relationships(self):
        contact = Contact.objects.create(name="Relationship Banker")
        deal = Deal.objects.create(title="Legacy Linked", primary_contact=contact)

        sync_contact_deal_links(contact, [])

        deal.refresh_from_db()
        self.assertIsNone(deal.primary_contact)

    @patch("ai_orchestrator.services.embedding_processor.EmbeddingService.vectorize_document")
    @patch("deals.tasks.process_deal_folder_background.apply_async")
    def test_confirm_deal_from_session_backfills_missing_fields(self, mock_apply_async, mock_vectorize_document):
        mock_vectorize_document.return_value = True
        session_id = "session-123"
        cache.set(
            f"folder_sync_{session_id}",
            {
                "folder_id": "folder-1",
                "drive_id": "drive-1",
                "file_tree": [{"id": "file-1", "name": "Deck.pdf"}],
                "user_email": "analyst@example.com",
                "preview_text": "Combined extracted text",
                "raw_thinking": "Folder reasoning trace",
                "passed_files": [{
                    "file_id": "file-1",
                    "file_name": "Deck.pdf",
                    "extracted_text": "Deck extracted text",
                    "normalized_text": "Deck normalized text",
                    "extraction_mode": "multimodal_model",
                    "transcription_status": "complete",
                }],
                "approved_file_ids": ["file-1"],
                "failed_files": [{"file_id": "file-2", "file_name": "Broken.pdf", "reason": "Unreadable"}],
                "preliminary_data": self.analysis_json,
            },
            timeout=3600,
        )
        deal = Deal.objects.create(title="Manual Title")

        result = FolderAnalysisService.confirm_deal_from_session(session_id, deal)

        self.assertEqual(result["status"], "success")
        mock_apply_async.assert_not_called()

        deal.refresh_from_db()
        analysis = deal.latest_analysis
        self.assertEqual(deal.title, "Manual Title")
        self.assertEqual(deal.funding_ask, "125")
        self.assertEqual(deal.city, "Mumbai")
        self.assertEqual(deal.deal_summary, "Structured summary from AI")
        self.assertEqual(deal.themes, ["Digital Lending", "Embedded Finance"])
        self.assertEqual(deal.extracted_text, "--- DOCUMENT: Deck.pdf ---\nDeck normalized text")
        self.assertEqual(deal.processing_status, "idle")
        self.assertEqual(analysis.thinking, "Folder reasoning trace")
        self.assertEqual(analysis.analysis_kind, AnalysisKind.INITIAL)
        self.assertEqual(
            analysis.analysis_json["metadata"]["analysis_input_files"],
            [{"file_id": "file-1", "file_name": "Deck.pdf"}],
        )
        self.assertEqual(
            analysis.analysis_json["metadata"]["documents_analyzed"],
            ["Deck.pdf"],
        )
        self.assertEqual(deal.documents.count(), 2)
        passed_doc = deal.documents.get(onedrive_id="file-1")
        self.assertEqual(passed_doc.initial_analysis_status, InitialAnalysisStatus.SELECTED_AND_ANALYZED)
        self.assertEqual(passed_doc.transcription_status, "complete")
        self.assertEqual(passed_doc.extraction_mode, "multimodal_model")
        failed_doc = deal.documents.get(onedrive_id="file-2")
        self.assertEqual(failed_doc.initial_analysis_status, InitialAnalysisStatus.SELECTED_FAILED)

    @patch("ai_orchestrator.services.embedding_processor.EmbeddingService.vectorize_document")
    def test_confirm_deal_from_session_returns_existing_confirmed_deal(self, mock_vectorize_document):
        mock_vectorize_document.return_value = True
        existing_deal = Deal.objects.create(title="Existing")
        origin_log = AIAuditLog.objects.create(
            source_type="onedrive_folder",
            source_id="folder-1",
            context_label="Selection Analysis",
            status="COMPLETED",
            is_success=True,
            source_metadata={"deal_id": str(existing_deal.id)},
        )
        session_id = "session-existing"
        cache.set(
            f"folder_sync_{session_id}",
            {
                "originating_audit_log_id": str(origin_log.id),
                "preliminary_data": self.analysis_json,
                "passed_files": [],
                "failed_files": [],
            },
            timeout=3600,
        )
        duplicate = Deal.objects.create(title="Duplicate")

        result = FolderAnalysisService.confirm_deal_from_session(session_id, duplicate)

        self.assertEqual(result["deal_id"], existing_deal.id)
        self.assertEqual(result["message"], "Deal already created from this analysis session.")
        self.assertFalse(Deal.objects.filter(id=duplicate.id).exists())

    @patch("ai_orchestrator.services.embedding_processor.EmbeddingService.vectorize_document")
    def test_confirm_deal_from_session_restores_folder_linkage_from_origin_log(self, mock_vectorize_document):
        mock_vectorize_document.return_value = True
        origin_log = AIAuditLog.objects.create(
            source_type="onedrive_folder",
            source_id="folder-xyz",
            context_label="Selection Analysis",
            status="COMPLETED",
            is_success=True,
            source_metadata={
                "folder_id": "folder-xyz",
                "drive_id": "drive-xyz",
                "file_tree": [{"id": "file-1", "name": "Deck.pdf", "path": "Deck.pdf"}],
                "analysis_input_files": [{"file_id": "file-1", "file_name": "Deck.pdf"}],
            },
        )
        session_id = "session-origin-log"
        cache.set(
            f"folder_sync_{session_id}",
            {
                "originating_audit_log_id": str(origin_log.id),
                "preliminary_data": self.analysis_json,
                "passed_files": [{
                    "file_id": "file-1",
                    "file_name": "Deck.pdf",
                    "extracted_text": "Deck extracted text",
                    "extraction_mode": "multimodal_model",
                    "transcription_status": "complete",
                }],
                "approved_file_ids": ["file-1"],
                "failed_files": [],
            },
            timeout=3600,
        )
        deal = Deal.objects.create(title="Linked Later")

        result = FolderAnalysisService.confirm_deal_from_session(session_id, deal)

        self.assertEqual(result["status"], "success")
        deal.refresh_from_db()
        self.assertEqual(deal.source_onedrive_id, "folder-xyz")
        self.assertEqual(deal.source_drive_id, "drive-xyz")

    @patch("ai_orchestrator.services.ai_processor.AIProcessorService")
    def test_analyze_selection_async_returns_real_preliminary_data(self, mock_ai_processor):
        cache.set(
            "folder_sync_session-1",
            {
                "folder_id": "folder-1",
                "drive_id": "drive-1",
                "user_email": "analyst@example.com",
                "passed_files": [
                    {"file_id": "keep-1", "file_name": "Deck.pdf", "extracted_text": "Important content"},
                    {"file_id": "skip-1", "file_name": "Model.xlsx", "extracted_text": "Old content"},
                ],
                "failed_files": [{"file_id": "bad-1", "file_name": "Broken.pdf", "reason": "Unreadable"}],
            },
            timeout=3600,
        )
        audit_log = AIAuditLog.objects.create(
            source_type="onedrive_folder",
            source_id="folder-1",
            model_used="qwen3.5:latest",
            system_prompt="queued",
            user_prompt="queued",
            status="PENDING",
            is_success=False,
        )
        mock_ai_processor.return_value.process_content.return_value = {
            "parsed_json": {"analyst_report": "Fresh report", "metadata": {}},
            "thinking": "New reasoning",
        }

        task_self = MagicMock()
        task_self.request.id = "task-1"
        result = analyze_selection_async(task_self, "session-1", str(audit_log.id), ["keep-1"])

        self.assertEqual(result["preliminary_data"]["analyst_report"], "Fresh report")
        self.assertIn("document_evidence", result["preliminary_data"])
        self.assertEqual(result["preliminary_data"]["metadata"]["documents_analyzed"], ["Deck.pdf"])
        self.assertEqual(len(result["passed_files"]), 1)
        self.assertEqual(result["passed_files"][0]["file_id"], "keep-1")
        self.assertEqual(result["passed_files"][0]["file_name"], "Deck.pdf")
        self.assertEqual(result["passed_files"][0]["normalized_text"], "Important content")
        self.assertIn("document_artifact", result["passed_files"][0])
        audit_log.refresh_from_db()
        self.assertEqual(len(audit_log.source_metadata["analysis_input_files"]), 1)
        self.assertEqual(audit_log.source_metadata["analysis_input_files"][0]["file_id"], "keep-1")
        self.assertEqual(audit_log.source_metadata["analysis_input_files"][0]["file_name"], "Deck.pdf")

    @patch("deals.tasks._vectorize_document_and_capture")
    @patch("deals.tasks.GraphAPIService")
    @patch("deals.tasks.DocumentProcessorService")
    @patch("ai_orchestrator.services.ai_processor.AIProcessorService")
    def test_analyze_additional_documents_async_retranscribes_partial_docs(
        self,
        mock_ai_processor,
        mock_doc_processor,
        mock_graph_service,
        mock_vectorize,
    ):
        deal = Deal.objects.create(title="Incremental", source_drive_id="drive-1", deal_summary="v1")
        doc = DealDocument.objects.create(
            deal=deal,
            title="Deck.pdf",
            document_type="Pitch Deck",
            onedrive_id="file-1",
            extracted_text="preview",
            transcription_status="partial",
            chunking_status="not_chunked",
            is_ai_analyzed=False,
        )
        audit_log = AIAuditLog.objects.create(
            source_type="vdr_incremental_analysis",
            source_id=str(deal.id),
            model_used="qwen3.5:latest",
            system_prompt="queued",
            user_prompt="queued",
            status="PENDING",
            is_success=False,
        )
        mock_graph_service.return_value.get_drive_item_content.return_value = b"pdf"
        mock_doc_processor.return_value.get_extraction_result.return_value = {
            "text": "full extracted text from OCR",
            "mode": "multimodal_model",
        }
        mock_vectorize.return_value = 3
        mock_ai_processor.return_value.process_content.return_value = {
            "analyst_report": "Version 2 findings",
            "metadata": {},
        }

        task_self = MagicMock()
        task_self.request.id = "task-2"
        result = analyze_additional_documents_async(task_self, str(deal.id), [str(doc.id)], str(audit_log.id))

        self.assertEqual(result["status"], "success")
        doc.refresh_from_db()
        self.assertEqual(doc.extracted_text, "full extracted text from OCR")
        self.assertEqual(doc.transcription_status, "complete")
        self.assertEqual(doc.extraction_mode, "multimodal_model")
        self.assertEqual(doc.is_ai_analyzed, True)
        self.assertEqual(deal.latest_analysis.analysis_kind, AnalysisKind.SUPPLEMENTAL)
        self.assertIn("canonical_snapshot", deal.latest_analysis.analysis_json)
        audit_log.refresh_from_db()
        self.assertEqual(audit_log.source_metadata["file_diagnostics"][0]["chunk_count"], 3)

    @patch("deals.tasks._vectorize_document_and_capture")
    @patch("deals.tasks.DocumentProcessorService")
    @patch("deals.tasks.GraphAPIService")
    def test_process_single_document_async_marks_preview_as_partial(
        self,
        mock_graph_service,
        mock_doc_processor,
        mock_vectorize,
    ):
        deal = Deal.objects.create(title="Preview Deal")
        mock_graph_service.return_value.get_drive_item_content.return_value = b"pdf"
        mock_doc_processor.return_value.get_extraction_result.return_value = {
            "text": "preview text from first pages",
            "mode": "multimodal_model",
        }
        mock_vectorize.return_value = 2

        task_self = MagicMock()
        task_self.request.id = "task-3"
        result = process_single_document_async(
            task_self,
            {"id": "file-1", "name": "Deck.pdf", "driveId": "drive-1"},
            str(deal.id),
            "analyst@example.com",
            True,
            None,
        )

        self.assertEqual(result["status"], "success")
        doc = DealDocument.objects.get(onedrive_id="file-1")
        self.assertEqual(doc.transcription_status, "partial")
        self.assertEqual(doc.is_ai_analyzed, False)
        self.assertIn(doc.normalized_text or "", ["preview text from first pages", doc.extracted_text])

    def test_document_artifact_service_reports_complete_and_degraded_statuses(self):
        deal = Deal.objects.create(title="Artifact Deal")
        complete_doc = DealDocument.objects.create(
            deal=deal,
            title="Complete.pdf",
            document_type="Other",
            extracted_text="Some extracted text",
            normalized_text="Some normalized text",
            evidence_json={
                "document_name": "Complete.pdf",
                "document_type": "Other",
                "document_summary": "Summary",
                "claims": [],
                "metrics": [],
                "tables_summary": [],
                "contacts_found": [],
                "risks": [],
                "open_questions": [],
                "citations": ["Complete.pdf"],
                "reasoning": "",
                "quality_flags": [],
                "normalized_text": "Some normalized text",
                "source_map": {"document_name": "Complete.pdf"},
            },
        )
        degraded_doc = DealDocument.objects.create(
            deal=deal,
            title="Fallback.pdf",
            document_type="Other",
            extracted_text="Fallback text",
            normalized_text="Fallback text",
            evidence_json={
                "document_name": "Fallback.pdf",
                "document_type": "Other",
                "document_summary": "Fallback text",
                "claims": [],
                "metrics": [],
                "tables_summary": [],
                "contacts_found": [],
                "risks": [],
                "open_questions": [],
                "citations": ["Fallback.pdf"],
                "reasoning": "",
                "quality_flags": ["fallback_artifact"],
                "normalized_text": "Fallback text",
                "source_map": {"document_name": "Fallback.pdf"},
            },
        )

        self.assertTrue(DocumentArtifactService.artifact_complete(complete_doc))
        self.assertEqual(DocumentArtifactService.artifact_status(degraded_doc), DocumentArtifactService.STATUS_DEGRADED)

    def test_document_artifact_service_exposes_partial_and_failed_terminal_states(self):
        deal = Deal.objects.create(title="Artifact State Deal")
        partial_doc = DealDocument.objects.create(
            deal=deal,
            title="Preview.pdf",
            extracted_text="Preview text",
            normalized_text="Preview text",
            transcription_status="partial",
        )
        failed_doc = DealDocument.objects.create(
            deal=deal,
            title="Unreadable.pdf",
            transcription_status="failed",
            chunking_status="failed",
        )

        self.assertEqual(
            DocumentArtifactService.artifact_status(partial_doc),
            DocumentArtifactService.STATUS_PARTIAL,
        )
        self.assertEqual(
            DocumentArtifactService.artifact_status(failed_doc),
            DocumentArtifactService.STATUS_FAILED,
        )
        self.assertFalse(DocumentArtifactService.artifact_complete(partial_doc))
        self.assertFalse(DocumentArtifactService.artifact_complete(failed_doc))

    def test_legacy_indexed_native_spreadsheet_is_complete_for_reports(self):
        deal = Deal.objects.create(title="Legacy Spreadsheet Deal")
        document = DealDocument.objects.create(
            deal=deal,
            title="Dashboard.xlsx",
            is_indexed=True,
            extraction_mode="chat_native_text",
            transcription_status="partial",
            chunking_status="chunked",
            normalized_text="Revenue\t100",
            evidence_json={
                "document_name": "Dashboard.xlsx",
                "document_type": "Other",
                "document_summary": "Revenue dashboard",
                "claims": [],
                "metrics": [],
                "tables_summary": [],
                "contacts_found": [],
                "risks": [],
                "open_questions": [],
                "citations": ["Dashboard.xlsx"],
                "reasoning": "",
                "quality_flags": [
                    "chat_direct_extraction",
                    "backend_fallback_extraction",
                    "partial_extraction",
                ],
                "normalized_text": "Revenue\t100",
                "source_map": {"document_name": "Dashboard.xlsx"},
                "source_metadata": {
                    "quality_flags": [
                        "chat_direct_extraction",
                        "backend_fallback_extraction",
                        "partial_extraction",
                    ],
                    "render_metadata": {"failed_pages": [], "vision_pages": []},
                },
            },
        )

        self.assertEqual(
            DocumentArtifactService.artifact_status(document),
            DocumentArtifactService.STATUS_COMPLETE,
        )
        self.assertTrue(DocumentArtifactService.artifact_complete(document))
        readiness = FolderAnalysisService.deal_analysis_readiness(deal)
        self.assertEqual(readiness["ready_count"], 1)
        self.assertEqual(readiness["gap_count"], 0)

    def test_document_artifact_service_normalizes_grounded_industry_evidence(self):
        artifact = DocumentArtifactService.artifact_from_file_record({
            "file_name": "Annual Report.pdf",
            "document_type": "Memo",
            "document_artifact": {
                "normalized_text": "The market reached INR 1,250 Cr in FY26.",
                "industry_overview": {
                    "citations": [
                        {
                            "id": "market-page",
                            "label": "Annual Report",
                            "page": "42",
                            "section": "Industry outlook",
                            "passage": "The addressable market reached INR 1,250 Cr.",
                        },
                        {
                            "id": "unsupported",
                            "label": "Missing passage",
                            "page": "43",
                        },
                    ],
                    "findings": [
                        {
                            "title": "Market expansion",
                            "summary": "The report describes sustained category expansion.",
                            "period": "FY26",
                            "as_of_date": "2026-03-31",
                            "source_ids": ["market-page"],
                        },
                        {
                            "title": "Unsupported finding",
                            "summary": "This citation does not resolve.",
                            "source_ids": ["unsupported"],
                        },
                    ],
                    "market_figures": [
                        {
                            "label": "Addressable market",
                            "value": "1250",
                            "unit": "INR Cr",
                            "period": "FY26",
                            "as_of_date": "2026-03-31",
                            "calculation_method": "Reported directly.",
                            "source_ids": ["market-page"],
                        },
                        {
                            "label": "Unusable growth",
                            "value": "not-a-number",
                            "unit": "%",
                            "period": "FY26",
                            "as_of_date": "not-a-date",
                            "calculation_method": "Unknown",
                            "source_ids": ["market-page"],
                        },
                    ],
                },
            },
        })

        overview = artifact["industry_overview"]
        self.assertEqual(len(overview["citations"]), 1)
        self.assertEqual(len(overview["findings"]), 1)
        self.assertEqual(len(overview["market_figures"]), 1)
        self.assertEqual(overview["market_figures"][0]["value"], 1250.0)
        self.assertEqual(overview["market_figures"][0]["source_ids"], ["market-page"])

        chunk_kinds = {
            chunk["metadata"]["chunk_kind"]
            for chunk in DocumentArtifactService.build_embedding_chunks(artifact)
        }
        self.assertIn("industry_finding", chunk_kinds)
        self.assertIn("industry_market_figure", chunk_kinds)

    def test_document_serializer_exposes_artifact_status(self):
        deal = Deal.objects.create(title="Serializer Deal")
        doc = DealDocument.objects.create(
            deal=deal,
            title="Evidence.pdf",
            document_type="Other",
            extracted_text="Source text",
            normalized_text="Source text",
            evidence_json=DocumentArtifactService.artifact_from_file_record(
                {"file_name": "Evidence.pdf", "extracted_text": "Source text", "document_type": "Other"}
            ),
        )

        serialized = DealDetailSerializer(instance=deal).data
        self.assertEqual(serialized["documents"][0]["artifact_status"], DocumentArtifactService.STATUS_DEGRADED)
        self.assertFalse(serialized["documents"][0]["artifact_complete"])

    def test_document_artifact_service_builds_embedding_chunk_families(self):
        artifact = {
            "document_name": "Metrics.pdf",
            "document_type": "Pitch Deck",
            "document_summary": "Revenue and EBITDA overview",
            "claims": ["Growth accelerated in FY25"],
            "metrics": [{"name": "EBITDA Margin", "value": "19%"}],
            "tables_summary": [{"title": "P&L", "rows": ["Revenue", "EBITDA"]}],
            "contacts_found": [],
            "risks": ["Customer concentration remains high"],
            "open_questions": [],
            "citations": ["Metrics.pdf"],
            "reasoning": "",
            "quality_flags": [],
            "normalized_text": "Normalized narrative text",
            "source_map": {"document_name": "Metrics.pdf"},
        }

        chunks = DocumentArtifactService.build_embedding_chunks(artifact)
        kinds = [chunk["metadata"]["chunk_kind"] for chunk in chunks]
        self.assertIn("normalized_text", kinds)
        self.assertIn("metric", kinds)
        self.assertIn("table_summary", kinds)
        self.assertIn("claim", kinds)
        self.assertIn("risk", kinds)

    def test_document_artifact_service_maps_phase2_table_definitions(self):
        artifact = DocumentArtifactService.artifact_from_file_record({
            "file_name": "Model.xlsx",
            "document_type": "Financial Model",
            "document_artifact": {
                "document_name": "Model.xlsx",
                "document_type": "Financial Model",
                "document_type_suggestion": {
                    "label": "Financial Model",
                    "display_label": "Financial Model",
                    "confidence": "High",
                    "rationale": "Workbook with financial tabs",
                },
                "document_summary": "Financial model summary",
                "claims": [],
                "metrics": [],
                "numeric_evidence": [],
                "table_definitions": [{"title": "P&L", "range": "A1:D10"}],
                "contacts_found": [],
                "risks": [],
                "open_questions": [],
                "diligence_gaps": [],
                "citations": ["Model.xlsx"],
                "quality_flags": [],
                "normalized_text": "Revenue and EBITDA by year.",
                "source_map": {"document_name": "Model.xlsx"},
            },
        })

        self.assertEqual(artifact["table_definitions"], [{"title": "P&L", "range": "A1:D10"}])
        self.assertEqual(artifact["tables_summary"], [{"title": "P&L", "range": "A1:D10"}])
        chunks = DocumentArtifactService.build_embedding_chunks(artifact)
        self.assertIn("table_summary", [chunk["metadata"]["chunk_kind"] for chunk in chunks])

    def test_vectorize_document_creates_multiple_chunk_families(self):
        deal = Deal.objects.create(title="Chunked Deal")
        doc = DealDocument.objects.create(
            deal=deal,
            title="Deck.pdf",
            document_type="Pitch Deck",
            extracted_text="Revenue grew quickly and EBITDA margin improved.",
            normalized_text="Revenue grew quickly and EBITDA margin improved.",
            evidence_json={
                "document_name": "Deck.pdf",
                "document_type": "Pitch Deck",
                "document_summary": "Revenue and profitability improved",
                "claims": ["Revenue momentum improved"],
                "metrics": [{"name": "EBITDA Margin", "value": "19%"}],
                "tables_summary": [{"title": "Financial Summary", "values": ["Revenue", "EBITDA"]}],
                "contacts_found": [],
                "risks": ["Concentration risk"],
                "open_questions": [],
                "citations": ["Deck.pdf"],
                "reasoning": "",
                "quality_flags": [],
                "normalized_text": "Revenue grew quickly and EBITDA margin improved.",
                "source_map": {"document_name": "Deck.pdf"},
            },
            source_map_json={"document_name": "Deck.pdf"},
            key_metrics_json=[{"name": "EBITDA Margin", "value": "19%"}],
            table_json=[{"title": "Financial Summary"}],
        )

        service = EmbeddingService()
        service.is_sqlite = True

        self.assertTrue(service.vectorize_document(doc))
        created_chunks = list(DocumentChunk.objects.filter(deal=deal, source_type='document', source_id=str(doc.id)))
        self.assertGreaterEqual(len(created_chunks), 4)
        chunk_kinds = {chunk.metadata.get("chunk_kind") for chunk in created_chunks}
        self.assertIn("normalized_text", chunk_kinds)
        self.assertIn("metric", chunk_kinds)
        self.assertIn("table_summary", chunk_kinds)
        doc.refresh_from_db()
        self.assertTrue(doc.is_indexed)
        self.assertEqual(doc.chunking_status, "chunked")
        self.assertIsNotNone(doc.last_chunked_at)

    def test_rerank_prefers_metric_chunks_for_numeric_queries(self):
        deal = Deal.objects.create(title="Ranking Deal")
        service = EmbeddingService()
        service.is_sqlite = True
        metric_chunk = DocumentChunk(
            deal=deal,
            source_type='document',
            source_id='doc-1',
            content='EBITDA Margin: 19%',
            metadata={"chunk_kind": "metric"},
        )
        text_chunk = DocumentChunk(
            deal=deal,
            source_type='document',
            source_id='doc-1',
            content='General company overview',
            metadata={"chunk_kind": "normalized_text"},
        )

        reranked = service._rerank_chunks([text_chunk, metric_chunk], "What is EBITDA margin?", 2)
        self.assertEqual(reranked[0].metadata.get("chunk_kind"), "metric")

    @patch("ai_orchestrator.models.AIAuditLog.objects.filter")
    @patch("deals.tasks.process_deal_folder_background.apply_async")
    def test_trigger_vdr_processing_queues_from_audit_log_metadata(self, mock_apply_async, mock_filter):
        mock_apply_async.return_value = MagicMock(id="task-123")

        deal = Deal.objects.create(
            title="Deferred VDR",
            source_onedrive_id="folder-1",
            source_drive_id="drive-1",
        )

        mock_log = MagicMock()
        mock_log.source_metadata = {
            "drive_id": "drive-1",
            "file_tree": [{"id": "file-1", "name": "Deck.pdf"}],
        }
        mock_queryset = MagicMock()
        mock_queryset.order_by.return_value = [mock_log]
        mock_filter.return_value = mock_queryset

        result = FolderAnalysisService.trigger_vdr_processing(deal)

        self.assertEqual(result["status"], "queued")
        audit = AIAuditLog.objects.get(id=result["audit_log_id"])
        self.assertEqual(audit.status, "PENDING")
        self.assertEqual(audit.celery_task_id, result["task_id"])
        self.assertEqual(audit.source_metadata["document_queue"][0]["name"], "Deck.pdf")
        mock_apply_async.assert_called_once()
        self.assertEqual(mock_apply_async.call_args.kwargs["task_id"], result["task_id"])
        self.assertEqual(
            mock_apply_async.call_args.kwargs["kwargs"]["audit_log_id"],
            str(audit.id),
        )
        deal.refresh_from_db()
        self.assertEqual(deal.processing_status, "processing")

    def test_trigger_vdr_processing_requires_persisted_folder_metadata(self):
        deal = Deal.objects.create(title="No Folder Context")

        result = FolderAnalysisService.trigger_vdr_processing(deal)

        self.assertIn("error", result)

    @patch("deals.tasks.process_deal_folder_background.apply_async")
    def test_resume_vdr_processing_reuses_cached_document_segments(self, mock_apply_async):
        mock_apply_async.return_value = MagicMock(id="task-resume")
        deal = Deal.objects.create(
            title="Resume VDR",
            source_onedrive_id="folder-resume",
            source_drive_id="drive-resume",
            processing_status="failed",
            processing_error="Worker stopped after two documents.",
        )

        with patch.object(
            FolderAnalysisService,
            "get_persisted_file_tree_for_deal",
            return_value=[{"id": "file-1", "name": "Deck.pdf"}],
        ):
            result = FolderAnalysisService.resume_vdr_processing(deal)

        self.assertEqual(result["status"], "queued")
        task_kwargs = mock_apply_async.call_args.kwargs["kwargs"]
        self.assertTrue(task_kwargs["resume_cached"])
        self.assertEqual(task_kwargs["coverage_policy"], "resume_cached")
        self.assertTrue(task_kwargs["audit_log_id"])
        deal.refresh_from_db()
        self.assertEqual(deal.processing_status, "processing")

    @patch("ai_orchestrator.models.AIAuditLog.objects.filter")
    @patch("deals.tasks.process_deal_folder_background.apply_async")
    def test_rerun_vdr_documents_queues_selected_files_through_the_vdr_pipeline(
        self,
        mock_apply_async,
        mock_filter,
    ):
        mock_apply_async.return_value = MagicMock(id="task-rerun")
        mock_filter.return_value.values_list.return_value = []

        deal = Deal.objects.create(
            title="Rerun VDR",
            source_onedrive_id="folder-1",
            source_drive_id="drive-1",
        )
        document = DealDocument.objects.create(
            deal=deal,
            title="Deck.pdf",
            onedrive_id="file-1",
        )

        with patch.object(
            FolderAnalysisService,
            "get_persisted_file_tree_for_deal",
            return_value=[{"id": "file-1", "name": "Deck.pdf"}],
        ):
            result = FolderAnalysisService.rerun_vdr_documents(deal, [str(document.id)])

        self.assertEqual(result["status"], "queued")
        self.assertEqual(result["document_count"], 1)
        mock_apply_async.assert_called_once()
        task_kwargs = mock_apply_async.call_args.kwargs["kwargs"]
        self.assertEqual(task_kwargs["coverage_policy"], "selected_documents")
        self.assertEqual(task_kwargs["file_tree_map"][0]["id"], "file-1")
        self.assertTrue(task_kwargs["audit_log_id"])
        deal.refresh_from_db()
        self.assertEqual(deal.processing_status, "processing")

    @patch("microsoft.services.graph_service.GraphAPIService")
    def test_persist_folder_tree_refreshes_the_saved_folder_snapshot(self, mock_graph_service):
        deal = Deal.objects.create(
            title="Rescanned Deal",
            source_onedrive_id="folder-rescan",
            source_drive_id="drive-rescan",
        )
        mock_graph_service.return_value.get_folder_tree.return_value = [
            {"id": "file-new", "name": "New memo.pdf", "path": "New memo.pdf"},
        ]

        file_count = FolderAnalysisService.persist_folder_tree(
            deal=deal,
            folder_id=deal.source_onedrive_id,
            drive_id=deal.source_drive_id,
            user_email="analyst@example.com",
        )

        self.assertEqual(file_count, 1)
        latest_log = AIAuditLog.objects.filter(
            source_type="onedrive_folder",
            source_id="folder-rescan",
        ).order_by("-created_at").first()
        self.assertEqual(latest_log.source_metadata["file_tree"][0]["id"], "file-new")


class BulkSyncResolutionAliasTests(TestCase):
    def test_synthesis_canonical_title_prefers_folder_identity_over_synthesized_title(self):
        artifact = {
            "deal_name": "Folder Backed Canonical Name",
            "portable_deal_data": {
                "deal_model_data": {
                    "title": "Investment Report: Renamed By Synthesis",
                }
            },
        }

        canonical = synthesis_canonical_title(artifact, "Folder_Backed_Canonical_Name")

        self.assertEqual(canonical, "Folder Backed Canonical Name")

    def test_folder_aliases_keeps_synthesized_title_only_as_compatibility_alias(self):
        artifact = {
            "deal_name": "Folder Backed Canonical Name",
            "portable_deal_data": {
                "deal_model_data": {
                    "title": "Investment Report: Renamed By Synthesis",
                }
            },
        }

        aliases = folder_aliases("Folder_Backed_Canonical_Name", artifact)

        self.assertEqual(aliases[0], "Folder Backed Canonical Name")
        self.assertIn("Investment Report: Renamed By Synthesis", aliases)

    def test_resolve_existing_deal_falls_back_to_distinctive_title_token(self):
        deal = Deal.objects.create(title="Example Target Holdings Private Limited")
        artifact = {
            "deal_name": "Example",
            "portable_deal_data": {"deal_model_data": {"title": "Example Target Holdings"}},
        }

        resolution = resolve_existing_deal("Example", artifact)

        self.assertEqual(resolution.deal, deal)
        self.assertEqual(resolution.matched_by, "fuzzy:Example")

    def test_resolve_existing_deal_avoids_ambiguous_fuzzy_matches(self):
        Deal.objects.create(title="Example Alpha Private Limited")
        Deal.objects.create(title="Example Beta Private Limited")
        artifact = {
            "deal_name": "Example",
            "portable_deal_data": {"deal_model_data": {"title": None}},
        }

        resolution = resolve_existing_deal("Example", artifact)

        self.assertIsNone(resolution.deal)


class RebuildDerivedDealStateCommandTests(TestCase):
    def _write_synthesis_fixture(self, base_dir: Path, folder_name: str, artifact: dict, report_text: str):
        deal_dir = base_dir / folder_name
        deal_dir.mkdir(parents=True, exist_ok=True)
        (deal_dir / "DEAL_SYNTHESIS.artifact.json").write_text(json.dumps(artifact), encoding="utf-8")
        (deal_dir / "INVESTMENT_REPORT.md").write_text(report_text, encoding="utf-8")
        return deal_dir

    @patch("deals.management.commands.rebuild_derived_deal_state.refresh_deal_embeddings")
    def test_rebuild_command_repairs_title_and_rebuilds_derived_state(self, mock_refresh_embeddings):
        deal = Deal.objects.create(
            title="Investment Report: Acme Finance",
            deal_status="Interesting",
            deal_summary="Old summary",
            funding_ask="999",
            industry="Old Industry",
            sector="Old Sector",
            city="Old City",
            state="Old State",
            country="Old Country",
            priority="High",
            deal_details="Old deal details",
            company_details="Old company details",
            priority_rationale="Old rationale",
            themes=["Old Theme"],
            legacy_investment_bank="Old Bank",
            extracted_text="Raw document corpus",
            is_indexed=True,
        )
        DealAnalysis.objects.create(
            deal=deal,
            version=1,
            analysis_kind=AnalysisKind.INITIAL,
            thinking="old thinking",
            ambiguities=["old ambiguity"],
            analysis_json={"deal_model_data": {"title": "Old Title"}, "analyst_report": "Old summary"},
        )
        DocumentChunk.objects.create(
            deal=deal,
            source_type="extracted_source",
            source_id="doc-1",
            content="Preserve me",
            metadata={"chunk_kind": "normalized_text", "chunk_index": 0},
        )
        DocumentChunk.objects.create(
            deal=deal,
            source_type="deal_summary",
            source_id=str(deal.id),
            content="Old derived summary",
            metadata={"title": deal.title, "chunk_index": 0},
        )
        DealRetrievalProfile.objects.create(
            deal=deal,
            profile_text="Old retrieval profile",
            embedding_model="test",
            metadata={"title": deal.title},
        )

        def fake_refresh_embeddings(refreshed_deal, embed_service=None):
            DocumentChunk.objects.create(
                deal=refreshed_deal,
                source_type="deal_summary",
                source_id=str(refreshed_deal.id),
                content=refreshed_deal.deal_summary,
                metadata={"title": refreshed_deal.title, "chunk_index": 0, "total_chunks": 1},
            )
            DealRetrievalProfile.objects.update_or_create(
                deal=refreshed_deal,
                defaults={
                    "profile_text": f"profile::{refreshed_deal.title}",
                    "embedding_model": "test",
                    "metadata": {"title": refreshed_deal.title},
                },
            )
            refreshed_deal.is_indexed = True
            refreshed_deal.save(update_fields=["is_indexed"])
            return True, True

        mock_refresh_embeddings.side_effect = fake_refresh_embeddings

        artifact = {
            "deal_name": "Acme Finance",
            "thinking_process": "Fresh synthesis reasoning",
            "portable_deal_data": {
                "deal_model_data": {
                    "title": "Acme Finance",
                    "industry": "NBFC",
                    "sector": "Fintech",
                    "funding_ask": "125",
                    "funding_ask_for": "Growth capital",
                    "priority": "Medium",
                    "city": "Mumbai",
                    "state": "Maharashtra",
                    "country": "India",
                    "themes": ["Digital Lending", "Embedded Finance"],
                    "deal_details": "Fresh deal details",
                    "company_details": "Fresh company details",
                    "priority_rationale": "Fresh rationale",
                },
                "metadata": {
                    "ambiguous_points": ["Verify collection efficiency"],
                    "documents_analyzed": ["Deck.pdf"],
                    "analysis_input_files": [{"file_name": "Deck.pdf"}],
                    "failed_files": [],
                },
                "analyst_report": "Artifact report body",
            },
            "metadata": {
                "documents_used": [{"document_name": "Deck.pdf", "document_type": "Pitch Deck"}],
                "documents_used_count": 1,
            },
        }
        report_text = "## Executive Summary\n\nThis is the rebuilt markdown report."

        with tempfile.TemporaryDirectory() as tmp_dir:
            base_dir = Path(tmp_dir)
            self._write_synthesis_fixture(base_dir, "Acme_Finance", artifact, report_text)

            call_command(
                "rebuild_derived_deal_state",
                "--apply",
                "--base-dir",
                str(base_dir),
            )

        deal.refresh_from_db()
        self.assertEqual(deal.title, "Acme Finance")
        self.assertEqual(deal.deal_status, "Interesting")
        self.assertEqual(deal.funding_ask, "125")
        self.assertEqual(deal.industry, "NBFC")
        self.assertEqual(deal.sector, "Fintech")
        self.assertEqual(deal.city, "Mumbai")
        self.assertEqual(deal.priority, "Medium")
        self.assertEqual(deal.deal_summary, report_text)
        self.assertEqual(deal.themes, ["Digital Lending", "Embedded Finance"])
        self.assertEqual(deal.extracted_text, "Raw document corpus")

        self.assertEqual(deal.analyses.count(), 1)
        rebuilt_analysis = deal.latest_analysis
        self.assertEqual(rebuilt_analysis.version, 1)
        self.assertEqual(rebuilt_analysis.analysis_kind, AnalysisKind.INITIAL)
        self.assertEqual(rebuilt_analysis.thinking, "Fresh synthesis reasoning")

        self.assertEqual(
            DocumentChunk.objects.filter(deal=deal, source_type="extracted_source").count(),
            1,
        )
        self.assertGreater(
            DocumentChunk.objects.filter(deal=deal, source_type="deal_summary").count(),
            0,
        )
        self.assertEqual(DealRetrievalProfile.objects.filter(deal=deal).count(), 1)
        mock_refresh_embeddings.assert_called_once()

    def test_rebuild_command_dry_run_does_not_mutate(self):
        deal = Deal.objects.create(
            title="Investment Report: Dry Run Finance",
            deal_summary="Old summary",
            funding_ask="999",
            deal_status="New",
        )
        DealAnalysis.objects.create(
            deal=deal,
            version=1,
            analysis_kind=AnalysisKind.INITIAL,
            thinking="old thinking",
            ambiguities=[],
            analysis_json={"deal_model_data": {"title": "Old Title"}, "analyst_report": "Old summary"},
        )
        DocumentChunk.objects.create(
            deal=deal,
            source_type="deal_summary",
            source_id=str(deal.id),
            content="Old derived summary",
            metadata={"title": deal.title, "chunk_index": 0},
        )
        DealRetrievalProfile.objects.create(
            deal=deal,
            profile_text="Old retrieval profile",
            embedding_model="test",
            metadata={"title": deal.title},
        )

        artifact = {
            "deal_name": "Dry Run Finance",
            "portable_deal_data": {
                "deal_model_data": {
                    "title": "Dry Run Finance",
                    "industry": "Lending",
                },
                "metadata": {"ambiguous_points": []},
                "analyst_report": "New report",
            },
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            base_dir = Path(tmp_dir)
            self._write_synthesis_fixture(base_dir, "Dry_Run_Finance", artifact, "## New report")

            call_command(
                "rebuild_derived_deal_state",
                "--base-dir",
                str(base_dir),
            )

        deal.refresh_from_db()
        self.assertEqual(deal.title, "Investment Report: Dry Run Finance")
        self.assertEqual(deal.deal_summary, "Old summary")
        self.assertEqual(deal.funding_ask, "999")
        self.assertEqual(deal.analyses.count(), 1)
        self.assertEqual(DocumentChunk.objects.filter(deal=deal, source_type="deal_summary").count(), 1)
        self.assertEqual(DealRetrievalProfile.objects.filter(deal=deal).count(), 1)

    def test_rebuild_command_prunes_deals_without_synthesis_artifacts(self):
        matched_deal = Deal.objects.create(title="Matched Finance")
        unmatched_deal = Deal.objects.create(title="Unmatched Finance")
        artifact = {
            "deal_name": "Matched Finance",
            "portable_deal_data": {
                "deal_model_data": {"title": "Matched Finance"},
                "metadata": {"ambiguous_points": []},
                "analyst_report": "Matched report",
            },
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            base_dir = Path(tmp_dir)
            self._write_synthesis_fixture(base_dir, "Matched_Finance", artifact, "## Matched report")

            call_command(
                "rebuild_derived_deal_state",
                "--apply",
                "--prune-unmatched-deals",
                "--prune-only",
                "--base-dir",
                str(base_dir),
            )

        self.assertTrue(Deal.objects.filter(id=matched_deal.id).exists())
        self.assertFalse(Deal.objects.filter(id=unmatched_deal.id).exists())


class VentureIntelligenceServiceTests(TestCase):
    def setUp(self):
        self.deal = Deal.objects.create(
            title="Flipkart",
            industry="Old Industry",
            sector="Old Sector",
            city="Old City"
        )
        self.service = VentureIntelligenceService()
        # Always use mock API key so tests never hit the live API.
        # Use `manage.py test_vi_connection --test-store` for live validation.
        self.service.api_key = "test-api-key"

        self.embedding_patcher = patch(
            "ai_orchestrator.services.embedding_processor.EmbeddingService._get_embedding",
            return_value=[0.1] * 1024
        )
        self.mock_get_embedding = self.embedding_patcher.start()

    def tearDown(self):
        self.embedding_patcher.stop()

    @patch("deals.services.venture_intelligence.requests.post")
    def test_fetch_company_details_success(self, mock_post):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"success": True, "results": {"profile": {"name": "Flipkart"}}}
        mock_post.return_value = mock_response

        data = self.service.fetch_company_details(company_name="Flipkart")
        self.assertTrue(data["success"])
        self.assertEqual(data["results"]["profile"]["name"], "Flipkart")
        mock_post.assert_called_once()

    @patch("deals.services.venture_intelligence.requests.post")
    def test_fetch_company_details_not_found(self, mock_post):
        mock_response = MagicMock()
        mock_response.status_code = 404
        mock_post.return_value = mock_response

        with self.assertRaises(ValueError):
            self.service.fetch_company_details(company_name="NonExistent")

    @patch.object(VentureIntelligenceService, "fetch_company_details")
    def test_resolved_cin_is_available_when_profile_fetch_fails(self, mock_fetch):
        mock_fetch.side_effect = ValueError("VI unavailable")
        resolution = {
            "cin": "U74999KA2012PTC066107",
            "entity_name": "Flipkart Private Limited",
            "confidence": 0.98,
            "source": "ai_web_search",
            "is_valid": True,
            "cin_candidates": [{
                "cin": "U74999KA2012PTC066107",
                "entity_name": "Flipkart Private Limited",
                "confidence": 0.98,
            }],
        }

        with self.assertRaises(VentureIntelligenceFetchError) as raised:
            self.service.fetch_company_details_from_resolution(resolution, company_name="Flipkart")

        self.assertEqual(raised.exception.resolved_cin, "U74999KA2012PTC066107")
        profile = self.service.persist_resolved_cin(
            self.deal.id,
            raised.exception.resolution,
            fetch_error=raised.exception,
        )
        self.assertEqual(profile.cin, "U74999KA2012PTC066107")
        self.assertEqual(profile.data_source, "vi_cin_resolution")
        self.assertTrue(VentureIntelligenceCompanyRelation.objects.filter(
            deal=self.deal,
            company_profile=profile,
            relation_type=VentureIntelligenceRelationType.TARGET,
        ).exists())

    def test_persist_resolved_cin_does_not_overwrite_existing_vi_profile(self):
        profile = VentureIntelligenceCompanyProfile.objects.create(
            cin="U74999KA2012PTC066107",
            name="Existing VI profile",
            registered_name="Existing VI Private Limited",
            industry="Retail",
            data_source="venture_intelligence",
            raw_profile_json={"results": {"profile": {"industry": "Retail"}}},
        )

        persisted = self.service.persist_resolved_cin(
            self.deal.id,
            {
                "cin": profile.cin,
                "entity_name": "Web result name",
                "source": "ai_web_search",
                "is_valid": True,
            },
            fetch_error=VentureIntelligenceFetchError("VI unavailable"),
        )

        persisted.refresh_from_db()
        self.assertEqual(persisted.name, "Existing VI profile")
        self.assertEqual(persisted.industry, "Retail")
        self.assertEqual(persisted.data_source, "venture_intelligence")
        self.assertEqual(
            persisted.raw_profile_json,
            {"results": {"profile": {"industry": "Retail"}}},
        )

    @patch("deals.services.venture_intelligence.AIProcessorService.process_content")
    def test_resolve_cin_via_ai(self, mock_process_content):
        mock_process_content.return_value = {
            "response": '{"cin": "U74999KA2012PTC066107", "entity_name": "Flipkart Private Limited", "confidence": 0.95}'
        }
        res = self.service.resolve_cin_via_ai("Flipkart")
        self.assertEqual(res["cin"], "U74999KA2012PTC066107")
        self.assertEqual(res["entity_name"], "Flipkart Private Limited")
        self.assertEqual(
            mock_process_content.call_args.kwargs["metadata"]["model_provider"],
            "vllm",
        )
        self.assertTrue(
            mock_process_content.call_args.kwargs["metadata"]["web_search_enabled"]
        )

    @patch("deals.services.venture_intelligence.AIProcessorService.process_content")
    def test_vi_demo_flag_does_not_mock_cin_web_search(self, mock_process_content):
        mock_process_content.return_value = {
            "response": '{"cin": "U99999DL2008PTC000001", "entity_name": "Searched Lenskart Entity", "confidence": 0.91}'
        }

        with patch.dict("os.environ", {"VI_COMPETITOR_DEMO_MODE": "1"}):
            res = self.service.resolve_cin_via_ai("Lenskart")

        self.assertEqual(res["cin"], "U99999DL2008PTC000001")
        self.assertEqual(res["entity_name"], "Searched Lenskart Entity")
        self.assertEqual(res["source"], "searxng_ai_search")
        mock_process_content.assert_called_once()

    @patch("deals.services.venture_intelligence.requests.post")
    def test_vi_demo_flag_still_uses_vi_http_lookup(self, mock_post):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"success": True, "results": {"profile": {"name": "Live VI Result"}}}
        mock_post.return_value = mock_response

        with patch.dict("os.environ", {"VI_COMPETITOR_DEMO_MODE": "1"}):
            data = self.service.fetch_company_details(cin="U99999DL2008PTC000001")

        self.assertEqual(data["results"]["profile"]["name"], "Live VI Result")
        mock_post.assert_called_once()
        _, kwargs = mock_post.call_args
        self.assertEqual(kwargs["json"], {"cin": "U99999DL2008PTC000001"})

    @patch("deals.services.venture_intelligence.requests.post")
    @patch("deals.services.venture_intelligence.AIProcessorService.process_content")
    def test_vi_demo_flag_does_not_resolve_name_aliases(self, mock_process_content, mock_post):
        mock_process_content.return_value = {"response": "{}"}
        mock_post.side_effect = ValueError("VI unavailable")

        with patch.dict("os.environ", {"VI_COMPETITOR_DEMO_MODE": "1"}):
            resolution = self.service.resolve_company_identity(company_name="JBL (Harman / Samsung)")

        self.assertEqual(resolution["source"], "unresolved")
        self.assertFalse(resolution["is_valid"])
        self.assertEqual(resolution["cin"], "")
        self.assertTrue(mock_post.called)

    @patch("deals.services.venture_intelligence.requests.post")
    @patch("deals.services.venture_intelligence.AIProcessorService.process_content")
    def test_enrich_deal_target(self, mock_process_content, mock_post):
        # Mock AI resolution to return a CIN
        mock_process_content.return_value = {
            "response": '{"cin": "U74999KA2012PTC066107", "entity_name": "Flipkart Private Limited"}'
        }
        
        # Mock VI API response
        mock_vi_response = MagicMock()
        mock_vi_response.status_code = 200
        mock_vi_response.json.return_value = {
            "success": True,
            "results": {
                "profile": {
                    "cin": "U74999KA2012PTC066107",
                    "name": "Flipkart",
                    "registered_name": "Flipkart Private Limited",
                    "website": "https://flipkart.com",
                    "industry": "Retail",
                    "sector": "E-Commerce",
                    "email": "contact@flipkart.com",
                    "year_founded": "2007",
                    "city": {"name": "Bengaluru"},
                    "total_funding": "3000",
                    "management_info": [
                        {"name": "Kalyan Krishnamurthy", "designation": "CEO", "belongs_to_firm_name": "Flipkart"}
                    ],
                    "board_info": [
                        {"name": "Sachin Bansal", "designation": "Director", "belongs_to_firm_name": "Flipkart Board"}
                    ]
                },
                "profit_loss": [
                    {"fy": "FY23", "fin_type": "Consolidated", "revenue": "10000"}
                ],
                "balance_sheet": [
                    {"fy": "FY23", "fin_type": "Consolidated", "assets": "5000"}
                ],
                "cash_flow": [
                    {"fy": "FY23", "fin_type": "Consolidated", "operating_cash": "800"}
                ]
            }
        }
        
        # Always use mocks — live API testing is done via `manage.py test_vi_connection --test-store`
        mock_post.side_effect = [Exception("Not found directly"), mock_vi_response]

        # Call enrich
        profile = self.service.enrich_deal(deal_id=self.deal.id, company_name="Flipkart")

        self.assertEqual(profile.cin, "U74999KA2012PTC066107")
        self.assertEqual(profile.name, "Flipkart")
        self.assertEqual(profile.industry, "Retail")
        self.assertEqual(profile.sector, "E-Commerce")

        # Check profiles, statements, relations created
        self.assertEqual(VentureIntelligenceCompanyProfile.objects.count(), 1)
        self.assertEqual(VentureIntelligenceFinancialStatement.objects.count(), 3)
        self.assertEqual(VentureIntelligenceCompanyRelation.objects.count(), 1)

        relation = VentureIntelligenceCompanyRelation.objects.first()
        self.assertEqual(relation.deal, self.deal)
        self.assertEqual(relation.relation_type, "target")

        # Check Deal update
        self.deal.refresh_from_db()
        self.assertEqual(self.deal.industry, "Retail")
        self.assertEqual(self.deal.sector, "E-Commerce")
        self.assertEqual(self.deal.city, "Bengaluru")
        self.assertEqual(self.deal.company_details, "Flipkart Private Limited")

        # Check Contacts created & linked
        self.assertEqual(Contact.objects.count(), 2)
        primary = self.deal.primary_contact
        self.assertIsNotNone(primary)
        self.assertEqual(primary.name, "Kalyan Krishnamurthy")
        self.assertEqual(primary.designation, "CEO")
        self.assertEqual(self.deal.additional_contacts.count(), 2)

    @patch("deals.services.venture_intelligence.requests.post")
    @patch("deals.services.venture_intelligence.AIProcessorService.process_content")
    def test_enrich_deal_full_schema(self, mock_process_content, mock_post):
        # Mock AI resolution to return a CIN
        mock_process_content.return_value = {
            "response": '{"cin": "U74999KA2012PTC066107", "entity_name": "Flipkart Private Limited"}'
        }

        # Mock VI API response with full nested schema
        mock_vi_response = MagicMock()
        mock_vi_response.status_code = 200
        mock_vi_response.json.return_value = {
            "success": True,
            "results": {
                "profile": {
                    "cin": "U74999KA2012PTC066107",
                    "name": "Flipkart",
                    "registered_name": "Flipkart Private Limited",
                    "website": "https://flipkart.com",
                    "industry": "Retail",
                    "sector": "E-Commerce",
                    "email": "contact@flipkart.com",
                    "year_founded": "2007",
                    "city": {"name": "Bengaluru", "state": "Karnataka", "region": "South", "country": "India"},
                    "total_funding": "3000",
                    "telephone": "123456",
                    "phone": "987654",
                    "linkedin": "https://linkedin.com/company/flipkart",
                    "tags": "ecommerce,retail,tech",
                    "listing_status": "Unlisted",
                    "additional_info": "Some extra notes here",
                    "management_info": [
                        {"name": "Kalyan Krishnamurthy", "designation": "CEO", "belongs_to_firm_name": "Flipkart"}
                    ],
                    "board_info": [
                        {"name": "Sachin Bansal", "designation": "Director", "belongs_to_firm_name": "Flipkart Board"}
                    ]
                },
                "cfs_profile": {
                    "short_name": "FK",
                    "previous_name": "Flipkart Online",
                    "full_name": "Flipkart Private Limited",
                    "business_description": "Online ecommerce store in India.",
                    "transacted_status": "Active",
                    "incorp_year": 2007,
                    "company_status": "Active",
                    "address": "Building 8",
                    "address_line2": "Tech Park",
                    "contact_name": "Kalyan",
                    "contact_designation": "CEO",
                    "auditor_name": "PwC",
                    "shp_year": 2023,
                    "shp_promoter": 15.5,
                    "shp_non_promoter": 84.5,
                    "is_xbrl": True,
                    "pincode": "560001",
                    "epfo_data": [
                        {"qrtr": "2023-Q1", "employees": 15000}
                    ]
                },
                "private_equity": {
                    "pe_investments": [
                        {
                            "round": "Series H",
                            "deal_date": "2021-07-01",
                            "amount": "3600",
                            "amount_inr": "26000",
                            "investors": ["GIC", "CPPIB", "SoftBank"],
                            "exit_status": "Active",
                            "company_valuation_post_money": "37600",
                            "revenue_multiple_post_money": "5.2",
                            "is_vc": "No",
                            "is_amount_hide": False,
                            "is_debt_deal": False,
                            "is_agg_hide": False
                        }
                    ],
                    "angel_investments": [
                        {
                            "date": "2009-01-01",
                            "investors": ["Angel Investor A"],
                            "is_exited": True,
                            "is_agg_hide": False
                        }
                    ],
                    "incubation_investments": [
                        {
                            "date": "2008-01-01",
                            "status": "Graduated",
                            "incubator": "Accelerator X"
                        }
                    ],
                    "pe_exits": [
                        {
                            "deal_type": "Secondary Sale",
                            "date": "2018-05-18",
                            "exit_investors": ["Tiger Global"],
                            "amount": "16000",
                            "exit_status": "Exited",
                            "valuation": "20000",
                            "revenue_multiple": "3.5",
                            "is_vc": False,
                            "is_hide_amount": False
                        }
                    ],
                    "pe_ipos": [
                        {
                            "date": "2025-12-01",
                            "ipo_investors": ["Public"],
                            "ipo_size": "5000",
                            "is_investor_sale": True,
                            "ipo_valuation": "40000",
                            "is_amount_hide": False,
                            "is_vc": False
                        }
                    ]
                },
                "merger_acquisition": [
                    {
                        "company": "Myntra",
                        "date": "2014-05-01",
                        "amount": "300",
                        "acquirer": "Flipkart",
                        "company_valuation": "300",
                        "company_valuation_post": "300",
                        "revenue_multiple": "1.2",
                        "revenue_multiple_post": "1.2",
                        "is_hide_amount": False,
                        "is_asset_sale": False,
                        "is_minority_deal": False
                    }
                ],
                "similar_cos": [
                    {
                        "name": "Amazon India",
                        "cin": "U51909KA2011FTC060489",
                        "sector": "E-Commerce",
                        "total_funding": "5000",
                        "latest_investment": {"round": "Corporate Round", "date": "2022-01-01", "amount": "1000"},
                        "city": "Bengaluru"
                    }
                ],
                "profit_loss": [
                    {"fy": "FY23", "fin_type": "Consolidated", "revenue": "10000"}
                ]
            }
        }
        
        # Always use mocks — live API testing is done via `manage.py test_vi_connection --test-store`
        mock_post.side_effect = [Exception("Not found directly"), mock_vi_response]

        # Call enrich
        profile = self.service.enrich_deal(deal_id=self.deal.id, company_name="Flipkart")

        # 1. Assert profile data
        self.assertEqual(profile.cin, "U74999KA2012PTC066107")
        self.assertEqual(profile.name, "Flipkart")
        self.assertEqual(profile.state, "Karnataka")
        self.assertEqual(profile.region, "South")
        self.assertEqual(profile.country, "India")
        self.assertEqual(profile.pincode, "560001")
        self.assertEqual(profile.telephone, "123456")
        self.assertEqual(profile.phone, "987654")
        self.assertEqual(profile.linkedin, "https://linkedin.com/company/flipkart")
        self.assertEqual(profile.tags, "ecommerce,retail,tech")
        self.assertEqual(profile.listing_status, "Unlisted")
        self.assertEqual(profile.additional_info, "Some extra notes here")
        self.assertEqual(profile.short_name, "FK")
        self.assertEqual(profile.previous_name, "Flipkart Online")
        self.assertEqual(profile.business_description, "Online ecommerce store in India.")
        self.assertEqual(profile.transacted_status, "Active")
        self.assertEqual(profile.incorp_year, 2007)
        self.assertEqual(profile.company_status, "Active")
        self.assertEqual(profile.address, "Building 8")
        self.assertEqual(profile.address_line2, "Tech Park")
        self.assertEqual(profile.contact_name, "Kalyan")
        self.assertEqual(profile.contact_designation, "CEO")
        self.assertEqual(profile.auditor_name, "PwC")
        self.assertEqual(profile.shp_year, 2023)
        self.assertEqual(profile.shp_promoter, 15.5)
        self.assertEqual(profile.shp_non_promoter, 84.5)
        self.assertTrue(profile.is_xbrl)

        # 2. Assert child table counts & values
        # Executives
        self.assertEqual(profile.executives.count(), 2)
        exec_mgmt = profile.executives.get(role_type='management')
        self.assertEqual(exec_mgmt.name, "Kalyan Krishnamurthy")
        self.assertEqual(exec_mgmt.designation, "CEO")
        self.assertEqual(exec_mgmt.belongs_to_firm_name, "Flipkart")

        exec_board = profile.executives.get(role_type='board')
        self.assertEqual(exec_board.name, "Sachin Bansal")
        self.assertEqual(exec_board.designation, "Director")
        self.assertEqual(exec_board.belongs_to_firm_name, "Flipkart Board")

        # PE Investments
        self.assertEqual(profile.pe_investments.count(), 1)
        pe_inv = profile.pe_investments.first()
        self.assertEqual(pe_inv.round, "Series H")
        self.assertEqual(pe_inv.amount, "3600")
        self.assertEqual(pe_inv.investors, ["GIC", "CPPIB", "SoftBank"])

        # Angel Investments
        self.assertEqual(profile.angel_investments.count(), 1)
        angel = profile.angel_investments.first()
        self.assertEqual(angel.date, "2009-01-01")
        self.assertEqual(angel.investors, ["Angel Investor A"])
        self.assertTrue(angel.is_exited)

        # Incubation Investments
        self.assertEqual(profile.incubation_investments.count(), 1)
        inc = profile.incubation_investments.first()
        self.assertEqual(inc.date, "2008-01-01")
        self.assertEqual(inc.incubator, "Accelerator X")

        # PE Exits
        self.assertEqual(profile.pe_exits.count(), 1)
        pe_ex = profile.pe_exits.first()
        self.assertEqual(pe_ex.deal_type, "Secondary Sale")
        self.assertEqual(pe_ex.amount, "16000")

        # PE IPOs
        self.assertEqual(profile.pe_ipos.count(), 1)
        ipo = profile.pe_ipos.first()
        self.assertEqual(ipo.date, "2025-12-01")
        self.assertEqual(ipo.ipo_size, "5000")

        # Mergers & Acquisitions
        self.assertEqual(profile.mergers_acquisitions.count(), 1)
        ma_rec = profile.mergers_acquisitions.first()
        self.assertEqual(ma_rec.company, "Myntra")
        self.assertEqual(ma_rec.amount, "300")

        # EPFO Data
        self.assertEqual(profile.epfo_data.count(), 1)
        epfo = profile.epfo_data.first()
        self.assertEqual(epfo.qrtr, "2023-Q1")
        self.assertEqual(epfo.employees, 15000)

        # Similar Companies
        self.assertEqual(profile.similar_companies.count(), 1)
        sim = profile.similar_companies.first()
        self.assertEqual(sim.name, "Amazon India")
        self.assertEqual(sim.cin, "U51909KA2011FTC060489")
        self.assertEqual(sim.total_funding, "5000")

        # 3. Assert RAG DocumentChunks created
        chunks = DocumentChunk.objects.filter(source_type='extracted_source', source_id=f"vi_{profile.id}")
        self.assertTrue(chunks.exists())
        all_chunks_text = "\n".join(chunk.content for chunk in chunks)
        self.assertIn("Flipkart", all_chunks_text)
        self.assertIn("Kalyan Krishnamurthy", all_chunks_text)
        self.assertIn("Sachin Bansal", all_chunks_text)

    def test_enrich_deal_with_raw_data(self):
        # Construct raw_data to mimic what's returned by preview endpoint / vi_data
        raw_data = {
            "success": True,
            "results": {
                "profile": {
                    "cin": "U74999KA2012PTC066107",
                    "name": "Flipkart",
                    "registered_name": "Flipkart Private Limited",
                    "website": "https://flipkart.com",
                    "industry": "Retail",
                    "sector": "E-Commerce",
                    "email": "contact@flipkart.com",
                    "year_founded": "2007",
                    "city": {"name": "Bengaluru", "state": "Karnataka", "region": "South", "country": "India"},
                    "total_funding": "3000",
                },
                "profit_loss": [
                    {"fy": "FY23", "fin_type": "Consolidated", "revenue": "10000"}
                ]
            },
            "resolution": {
                "cin": "U74999KA2012PTC066107",
                "entity_name": "Flipkart Private Limited",
                "confidence": 1.0,
                "source": "pre_resolved",
                "is_valid": True,
            }
        }

        # Call enrich_deal with raw_data. This should NOT perform any HTTP or AI resolution calls.
        # If it tries, it will fail because we have not mocked requests.post/AIProcessorService here.
        profile = self.service.enrich_deal(deal_id=self.deal.id, raw_data=raw_data)

        self.assertEqual(profile.cin, "U74999KA2012PTC066107")
        self.assertEqual(profile.name, "Flipkart")
        self.assertEqual(profile.industry, "Retail")
        self.assertEqual(profile.sector, "E-Commerce")

        # Verify database structures were created
        self.assertEqual(VentureIntelligenceCompanyProfile.objects.count(), 1)
        self.assertEqual(VentureIntelligenceFinancialStatement.objects.count(), 1)
        self.assertEqual(VentureIntelligenceCompanyRelation.objects.count(), 1)


class VentureIntelligenceViewTests(TestCase):
    def setUp(self):
        cache.clear()
        self.user = User.objects.create_user(username="testuser", password="testpassword")
        self.client = APIClient()
        self.client.force_authenticate(user=self.user)
        self.deal = Deal.objects.create(
            title="Flipkart",
            industry="Old Industry",
            sector="Old Sector",
            city="Old City"
        )

    @patch("celery.result.AsyncResult")
    @patch("deals.tasks.fetch_competitors_async_task.apply_async")
    def test_competitor_research_reuses_running_task(self, mock_apply_async, mock_async_result):
        mock_apply_async.side_effect = lambda **kwargs: SimpleNamespace(id=kwargs["task_id"])
        mock_async_result.return_value.status = "STARTED"
        url = reverse("deal-fetch-competitors", kwargs={"pk": self.deal.id})

        first = self.client.post(url, {}, format="json")
        second = self.client.post(url, {}, format="json")

        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        self.assertEqual(second.data["task_id"], first.data["task_id"])
        self.assertTrue(second.data["reused"])
        self.assertEqual(mock_apply_async.call_count, 1)
        self.assertEqual(mock_apply_async.call_args.kwargs["queue"], "high_priority")

    @patch("celery.result.AsyncResult")
    @patch("deals.tasks.fetch_competitors_async_task.apply_async")
    def test_competitor_research_can_refresh_after_completion(self, mock_apply_async, mock_async_result):
        mock_apply_async.side_effect = lambda **kwargs: SimpleNamespace(id=kwargs["task_id"])
        mock_async_result.return_value.status = "SUCCESS"
        url = reverse("deal-fetch-competitors", kwargs={"pk": self.deal.id})

        first = self.client.post(url, {}, format="json")
        refreshed = self.client.post(url, {}, format="json")

        self.assertNotEqual(refreshed.data["task_id"], first.data["task_id"])
        self.assertFalse(refreshed.data["reused"])
        self.assertEqual(mock_apply_async.call_count, 2)

    @patch("celery.result.AsyncResult")
    @patch("deals.tasks.fetch_company_news_async_task.apply_async")
    def test_company_news_research_reuses_running_task(self, mock_apply_async, mock_async_result):
        mock_apply_async.side_effect = lambda **kwargs: SimpleNamespace(id=kwargs["task_id"])
        mock_async_result.return_value.status = "STARTED"
        url = reverse("deal-fetch-company-news", kwargs={"pk": self.deal.id})

        first = self.client.post(url, {}, format="json")
        second = self.client.post(url, {}, format="json")

        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        self.assertEqual(second.data["task_id"], first.data["task_id"])
        self.assertTrue(second.data["reused"])
        self.assertEqual(mock_apply_async.call_count, 1)

    @patch("celery.result.AsyncResult")
    @patch("deals.tasks.fetch_company_news_async_task.apply_async")
    def test_company_news_research_can_refresh_after_completion(self, mock_apply_async, mock_async_result):
        mock_apply_async.side_effect = lambda **kwargs: SimpleNamespace(id=kwargs["task_id"])
        mock_async_result.return_value.status = "SUCCESS"
        url = reverse("deal-fetch-company-news", kwargs={"pk": self.deal.id})

        first = self.client.post(url, {}, format="json")
        refreshed = self.client.post(url, {}, format="json")

        self.assertNotEqual(refreshed.data["task_id"], first.data["task_id"])
        self.assertFalse(refreshed.data["reused"])
        self.assertEqual(mock_apply_async.call_count, 2)

    @patch("deals.services.venture_intelligence.VentureIntelligenceService.fetch_company_details")
    def test_preview_view_success(self, mock_fetch):
        mock_fetch.return_value = {"success": True, "results": {"profile": {"name": "Flipkart", "cin": "U74999KA2012PTC066107"}}}
        
        response = self.client.post(
            reverse("vi-preview"),
            {"company_name": "Flipkart", "cin": "U74999KA2012PTC066107"},
            format="json"
        )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.data["success"])
        self.assertEqual(response.data["resolved_cin"], "U74999KA2012PTC066107")

    @patch("deals.services.venture_intelligence.VentureIntelligenceService.resolve_cin_candidates_via_ai")
    @patch("deals.services.venture_intelligence.VentureIntelligenceService.fetch_company_details")
    def test_preview_view_resolves_cin(self, mock_fetch, mock_resolve_cin_candidates):
        mock_resolve_cin_candidates.return_value = [{
            "cin": "U74999KA2012PTC066107",
            "entity_name": "Flipkart Private Limited",
            "confidence": 0.95,
            "is_valid": True,
        }]
        mock_fetch.return_value = {"success": True, "results": {"profile": {"name": "Flipkart"}}}
        
        response = self.client.post(
            reverse("vi-preview"),
            {"company_name": "Flipkart"},
            format="json"
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data["resolved_cin"], "U74999KA2012PTC066107")

    def test_preview_view_bad_request(self):
        response = self.client.post(
            reverse("vi-preview"),
            {},
            format="json"
        )
        self.assertEqual(response.status_code, 400)

    @patch("deals.services.venture_intelligence.VentureIntelligenceService.enrich_deal")
    def test_enrich_view_success(self, mock_enrich):
        profile = VentureIntelligenceCompanyProfile.objects.create(
            cin="U74999KA2012PTC066107",
            name="Flipkart"
        )
        mock_enrich.return_value = profile
        
        response = self.client.post(
            reverse("deal-enrich", kwargs={"pk": self.deal.id}),
            {"company_name": "Flipkart", "cin": "U74999KA2012PTC066107", "relation_type": "target"},
            format="json"
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data["status"], "success")
        self.assertEqual(response.data["profile"]["cin"], "U74999KA2012PTC066107")

    @patch("deals.tasks.enrich_deal_vi_async_task.apply_async")
    def test_peer_enrichment_returns_to_competitors(self, mock_apply_async):
        mock_apply_async.return_value.id = "celery-vi-peer"
        response = self.client.post(
            reverse("deal-enrich", kwargs={"pk": self.deal.id}),
            {"company_name": "Example Peer", "relation_type": "competitor", "async": True},
            format="json",
        )
        self.assertEqual(response.status_code, 200)
        audit = AIAuditLog.objects.get(id=response.data["audit_log_id"])
        self.assertEqual(
            audit.source_metadata["result_route"],
            f"/deals/{self.deal.id}?tab=competitors#venture-intelligence-section",
        )

    @patch("deals.tasks.enrich_deal_vi_async_task.apply_async")
    def test_async_enrich_creates_ai_history_record(self, mock_apply_async):
        mock_apply_async.return_value.id = "celery-vi-1"

        response = self.client.post(
            reverse("deal-enrich", kwargs={"pk": self.deal.id}),
            {
                "company_name": "Project Stale Browser Value",
                "relation_type": "target",
                "async": True,
            },
            format="json",
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data["status"], "queued")
        self.assertEqual(response.data["task_id"], "celery-vi-1")
        audit_log = AIAuditLog.objects.get(id=response.data["audit_log_id"])
        self.assertEqual(audit_log.source_type, "deal_enrichment")
        self.assertEqual(audit_log.source_id, str(self.deal.id))
        self.assertEqual(audit_log.status, "PENDING")
        self.assertEqual(audit_log.celery_task_id, "celery-vi-1")
        self.assertEqual(audit_log.source_metadata["relation_type"], "target")
        self.assertEqual(audit_log.source_metadata["company_name"], "Flipkart")
        self.assertEqual(
            mock_apply_async.call_args.kwargs["kwargs"]["company_name"],
            "Flipkart",
        )
        self.assertEqual(
            mock_apply_async.call_args.kwargs["kwargs"]["audit_log_id"],
            str(audit_log.id),
        )

    @patch("deals.tasks.enrich_deal_vi_async_task.apply_async")
    def test_async_enrich_keeps_supplied_name_while_deal_title_is_placeholder(self, mock_apply_async):
        mock_apply_async.return_value.id = "celery-vi-placeholder"
        self.deal.title = "Project Acumen"
        self.deal.save(update_fields=["title"])

        response = self.client.post(
            reverse("deal-enrich", kwargs={"pk": self.deal.id}),
            {
                "company_name": "Posidex Technologies Private Limited",
                "relation_type": "target",
                "async": True,
            },
            format="json",
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            mock_apply_async.call_args.kwargs["kwargs"]["company_name"],
            "Posidex Technologies Private Limited",
        )

    @patch("deals.tasks.broadcast_audit_log_update")
    @patch("deals.services.venture_intelligence.VentureIntelligenceService.enrich_deal")
    def test_async_enrich_worker_completes_ai_history_record(self, mock_enrich, _mock_broadcast):
        self.deal.title = "Posidex Technologies Private Limited"
        self.deal.save(update_fields=["title"])
        profile = VentureIntelligenceCompanyProfile.objects.create(
            cin="U74999KA2012PTC066107",
            name="Flipkart",
        )
        mock_enrich.return_value = profile
        audit_log = AIAuditLog.objects.create(
            source_type="deal_enrichment",
            source_id=str(self.deal.id),
            context_label="Venture Intelligence: Flipkart",
            model_used="test",
            system_prompt="",
            user_prompt="",
            raw_response="",
            status="PENDING",
            is_success=False,
        )

        result = enrich_deal_vi_async_task.run(
            deal_id=str(self.deal.id),
            company_name="Project Acumen",
            relation_type="target",
            audit_log_id=str(audit_log.id),
        )

        audit_log.refresh_from_db()
        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(result["audit_log_id"], str(audit_log.id))
        self.assertEqual(audit_log.status, "COMPLETED")
        self.assertTrue(audit_log.is_success)
        self.assertIsNotNone(audit_log.completed_at)
        self.assertEqual(
            audit_log.source_metadata["company_name"],
            "Posidex Technologies Private Limited",
        )
        self.assertEqual(audit_log.parsed_json["profile_id"], str(profile.id))
        self.assertEqual(
            mock_enrich.call_args.kwargs["company_name"],
            "Posidex Technologies Private Limited",
        )

    @patch("deals.tasks.broadcast_audit_log_update")
    @patch("deals.services.venture_intelligence.VentureIntelligenceService.enrich_deal")
    def test_async_enrich_persists_cin_when_profile_fetch_fails(self, mock_enrich, _mock_broadcast):
        resolution = {
            "cin": "U74999KA2012PTC066107",
            "entity_name": "Flipkart Private Limited",
            "confidence": 0.97,
            "source": "ai_web_search",
            "is_valid": True,
            "cin_candidates": [{"cin": "U74999KA2012PTC066107", "confidence": 0.97}],
        }
        mock_enrich.side_effect = VentureIntelligenceFetchError(
            "VI unavailable", resolution=resolution, cin_errors=["VI unavailable"]
        )
        audit_log = AIAuditLog.objects.create(
            source_type="deal_enrichment",
            source_id=str(self.deal.id),
            context_label="Venture Intelligence: Flipkart",
            model_used="test",
            system_prompt="",
            user_prompt="",
            raw_response="",
            status="PENDING",
            is_success=False,
        )

        result = enrich_deal_vi_async_task.run(
            deal_id=str(self.deal.id),
            company_name="Flipkart",
            relation_type="target",
            audit_log_id=str(audit_log.id),
        )

        audit_log.refresh_from_db()
        self.assertEqual(result["status"], "PARTIAL")
        self.assertEqual(result["resolved_cin"], "U74999KA2012PTC066107")
        self.assertEqual(audit_log.status, "FAILED")
        self.assertEqual(audit_log.source_metadata["resolved_cin"], "U74999KA2012PTC066107")
        profile = VentureIntelligenceCompanyProfile.objects.get(cin="U74999KA2012PTC066107")
        self.assertTrue(VentureIntelligenceCompanyRelation.objects.filter(
            deal=self.deal, company_profile=profile,
        ).exists())

    @patch("celery.result.AsyncResult")
    def test_async_enrich_status_returns_partial_profile_with_resolved_cin(self, mock_async_result):
        profile = VentureIntelligenceCompanyProfile.objects.create(
            cin="U74999KA2012PTC066107",
            name="Flipkart Private Limited",
            data_source="vi_cin_resolution",
        )
        mock_async_result.return_value.status = "SUCCESS"
        mock_async_result.return_value.result = {
            "status": "PARTIAL",
            "resolved_cin": profile.cin,
            "profile_id": str(profile.id),
            "error": "VI unavailable",
            "audit_log_id": None,
        }

        response = self.client.get(reverse(
            "deal-enrich-status",
            kwargs={"pk": self.deal.id, "task_id": "celery-vi-partial"},
        ))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data["status"], "PARTIAL")
        self.assertEqual(response.data["resolved_cin"], profile.cin)
        self.assertEqual(response.data["profile"]["cin"], profile.cin)
        self.assertEqual(response.data["error"], "VI unavailable")

    def test_enrich_view_unauthenticated(self):
        self.client.force_authenticate(user=None)
        response = self.client.post(
            reverse("deal-enrich", kwargs={"pk": self.deal.id}),
            {"company_name": "Flipkart"},
            format="json"
        )
        self.assertEqual(response.status_code, 401)
