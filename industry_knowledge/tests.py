from unittest.mock import Mock, patch

from django.contrib.auth.models import User
from django.test import SimpleTestCase, TestCase
from rest_framework.test import APIClient

from accounts.models import Profile
from deals.models import Deal, DealDocument
from meetings.models import MeetingNote
from .models import IATheme, KnowledgeDocument, NewsArticle, NewsSource
from .services import classify_industry_name, ingest_source


class IndustryClassificationTests(SimpleTestCase):
    def test_mixed_label_uses_leading_business(self):
        self.assertEqual(classify_industry_name("Fintech / Consumer Lending")[0], "Financial Services")
        self.assertEqual(classify_industry_name("Agri-Tech / E-commerce")[0], "Agriculture & Food")

    def test_missing_classification_is_explicit(self):
        self.assertEqual(classify_industry_name("External diligence required")[0], "Other / Unclassified")


class IndustryKnowledgeApiTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="analyst", password="password")
        self.profile = Profile.objects.create(user=self.user, name="Analyst", email="analyst-knowledge@example.com")
        self.deal = Deal.objects.create(title="Healthcare platform", sector="Healthcare")
        self.document = DealDocument.objects.create(deal=self.deal, title="Healthcare market report", document_type="Other", is_indexed=True, uploaded_by=self.profile)
        self.note = MeetingNote.objects.create(title="Industry expert call", body="Market structure discussion", is_indexed=True, created_by=self.profile)
        self.note.deals.add(self.deal)
        self.client = APIClient()
        self.client.force_authenticate(self.user)

    def test_publishes_indexed_report_with_metadata(self):
        response = self.client.post("/api/industry-knowledge/documents/", {
            "kind": "REPORT", "title": "Healthcare market report", "publisher": "Internal research",
            "sector": "Healthcare", "themes": ["Care delivery"], "visibility": "INTERNAL",
            "deal_document_id": str(self.document.id),
        }, format="json")
        self.assertEqual(response.status_code, 201, response.data)
        self.assertEqual(response.data["source_deal"]["id"], str(self.deal.id))
        self.assertTrue(response.data["is_indexed"])

    def test_transcript_requires_confidentiality(self):
        response = self.client.post("/api/industry-knowledge/documents/", {
            "kind": "TRANSCRIPT", "title": "Expert call", "meeting_note_id": str(self.note.id),
        }, format="json")
        self.assertEqual(response.status_code, 400)
        self.assertIn("confidentiality", response.data)

    def test_publishes_transcript_with_participants_and_redaction_note(self):
        response = self.client.post("/api/industry-knowledge/documents/", {
            "kind": "TRANSCRIPT", "title": "Expert call", "meeting_note_id": str(self.note.id),
            "publisher": "Investment team", "participants": "Partner; sector expert",
            "confidentiality": "IA internal", "redaction_note": "Names anonymised",
        }, format="json")
        self.assertEqual(response.status_code, 201, response.data)
        self.assertEqual(response.data["participants"], "Partner; sector expert")
        self.assertEqual(response.data["redaction_note"], "Names anonymised")

    def test_user_can_follow_and_unfollow_theme(self):
        theme = IATheme.objects.create(name="Fintech")
        followed = self.client.post(f"/api/industry-knowledge/themes/{theme.id}/subscribe/")
        self.assertEqual(followed.status_code, 200, followed.data)
        self.assertTrue(followed.data["is_subscribed"])
        unfollowed = self.client.post(f"/api/industry-knowledge/themes/{theme.id}/unsubscribe/")
        self.assertEqual(unfollowed.status_code, 200, unfollowed.data)
        self.assertFalse(unfollowed.data["is_subscribed"])

    def test_restricted_document_is_visible_to_publisher(self):
        KnowledgeDocument.objects.create(kind="REPORT", title="Restricted", visibility="RESTRICTED", deal_document=self.document, published_by=self.profile)
        response = self.client.get("/api/industry-knowledge/documents/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data["count"], 1)

    def test_user_can_save_dismiss_and_link_news(self):
        source = NewsSource.objects.create(name="Test source")
        article = NewsArticle.objects.create(source=source, title="Funding update", url="https://example.com/story")
        self.assertEqual(self.client.post(f"/api/industry-knowledge/news/{article.id}/save/").status_code, 200)
        self.assertTrue(article.saved_by.filter(id=self.user.id).exists())
        self.assertEqual(self.client.post(f"/api/industry-knowledge/news/{article.id}/link-deal/", {"deal_id": str(self.deal.id)}, format="json").status_code, 200)
        self.assertTrue(article.linked_deals.filter(id=self.deal.id).exists())
        self.assertEqual(self.client.post(f"/api/industry-knowledge/news/{article.id}/dismiss/").status_code, 204)


class NewsIngestionTests(TestCase):
    @patch("industry_knowledge.services.requests.get")
    def test_ingestion_deduplicates_and_maps_themes(self, get):
        theme = IATheme.objects.create(name="Healthcare", keywords=["healthcare", "hospital"])
        source = NewsSource.objects.create(name="Publisher", feed_url="https://example.com/feed", is_active=True)
        response = Mock()
        response.content = b"<rss><channel><item><title>Healthcare funding</title><link>https://example.com/a</link><description>Hospital platform</description><pubDate>Wed, 02 Oct 2024 10:00:00 GMT</pubDate></item></channel></rss>"
        response.raise_for_status.return_value = None
        get.return_value = response
        self.assertEqual(ingest_source(source)["created"], 1)
        self.assertEqual(ingest_source(source)["created"], 0)
        article = NewsArticle.objects.get(url="https://example.com/a")
        self.assertEqual(list(article.themes.values_list("id", flat=True)), [theme.id])

    @patch("industry_knowledge.services._ai_classifications")
    @patch("industry_knowledge.services._search_entries")
    def test_web_discovery_uses_ai_classification(self, search_entries, classifications):
        theme = IATheme.objects.create(name="Climate", keywords=["climate"])
        source = NewsSource.objects.create(name="Public publisher", homepage_url="https://publisher.example", is_active=True)
        search_entries.return_value = [{
            "title": "Battery company raises capital", "url": "https://publisher.example/battery",
            "summary": "The company develops storage systems.", "author": "", "published_at": "2026-08-30T09:00:00Z",
        }]
        classifications.return_value = {
            "https://publisher.example/battery": {"themes": ["Climate"], "companies": ["Battery Co"]}
        }
        result = ingest_source(source)
        article = NewsArticle.objects.get(url="https://publisher.example/battery")
        self.assertEqual(result["discovery"], "searxng_ai")
        self.assertEqual(article.companies, ["Battery Co"])
        self.assertEqual(list(article.themes.values_list("id", flat=True)), [theme.id])

    def test_licensed_source_requires_approved_feed(self):
        source = NewsSource.objects.create(name="Licensed", homepage_url="https://licensed.example", requires_licensed_api=True)
        with self.assertRaisesRegex(ValueError, "approved feed or API"):
            ingest_source(source)


class IndustryViewSetTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="analyst2", password="password")
        self.deal1 = Deal.objects.create(title="Fintech App", industry="Fintech", deal_status="New")
        self.deal2 = Deal.objects.create(title="PayTech Solutions", industry="Fintech", deal_status="Interesting")
        self.deal3 = Deal.objects.create(title="Cold Storage Logistics", industry="Cold Chain", deal_status="Passed")
        self.client = APIClient()
        self.client.force_authenticate(self.user)

    def test_list_industries_syncs_from_deals(self):
        response = self.client.get("/api/industry-knowledge/industries/")
        self.assertEqual(response.status_code, 200)
        names = [item["name"] for item in response.data]
        self.assertIn("Fintech", names)
        self.assertIn("Cold Chain", names)
        fintech = next(item for item in response.data if item["name"] == "Fintech")
        self.assertEqual(fintech["deals_count"], 2)
        self.assertEqual(fintech["parent_name"], "Financial Services")
        self.assertEqual(fintech["classification_status"], "AUTO_CHECKED")

    def test_list_consolidates_formatting_duplicates(self):
        Deal.objects.create(title="Spacing variant", industry="Fin tech", deal_status="New")
        response = self.client.get("/api/industry-knowledge/industries/")

        self.assertEqual(response.status_code, 200)
        fintech_rows = [item for item in response.data if item["name"].replace(" ", "").lower() == "fintech"]
        self.assertEqual(len(fintech_rows), 1)
        self.assertEqual(fintech_rows[0]["deals_count"], 3)

    def test_human_taxonomy_correction_survives_automatic_checks(self):
        first = self.client.get("/api/industry-knowledge/industries/")
        cold_chain = next(item for item in first.data if item["name"] == "Cold Chain")
        healthcare = next(item for item in first.data if item["name"] == "Healthcare")

        updated = self.client.patch(
            f"/api/industry-knowledge/industries/{cold_chain['id']}/",
            {"parent": healthcare["id"]},
            format="json",
        )
        refreshed = self.client.get("/api/industry-knowledge/industries/")
        row = next(item for item in refreshed.data if item["name"] == "Cold Chain")

        self.assertEqual(updated.status_code, 200)
        self.assertEqual(str(row["parent"]), str(healthcare["id"]))
        self.assertEqual(row["classification_status"], "HUMAN_REVIEWED")

    def test_retrieve_industry_returns_historic_deals(self):
        response = self.client.get("/api/industry-knowledge/industries/")
        fintech_id = next(item["id"] for item in response.data if item["name"] == "Fintech")
        detail = self.client.get(f"/api/industry-knowledge/industries/{fintech_id}/")
        self.assertEqual(detail.status_code, 200)
        self.assertEqual(detail.data["name"], "Fintech")
        self.assertEqual(detail.data["deals_count"], 2)
        deal_titles = [d["title"] for d in detail.data["deals"]]
        self.assertIn("Fintech App", deal_titles)
        self.assertIn("PayTech Solutions", deal_titles)

    def test_merge_industries_updates_deals_and_provenance(self):
        self.client.get("/api/industry-knowledge/industries/")
        from industry_knowledge.models import Industry
        from deals.models import DealFieldProvenance

        cold_chain = Industry.objects.get(name="Cold Chain")
        fintech = Industry.objects.get(name="Fintech")
        cold_chain.preferred_domains = ["source.example"]
        cold_chain.research_instructions = "Prefer dated industry reports."
        cold_chain.save()
        child = Industry.objects.create(name="Cold storage", parent=cold_chain)

        merge_response = self.client.post("/api/industry-knowledge/industries/merge/", {
            "source_industry_id": str(cold_chain.id),
            "target_industry_id": str(fintech.id),
        }, format="json")

        self.assertEqual(merge_response.status_code, 200, merge_response.data)
        self.deal3.refresh_from_db()
        self.assertEqual(self.deal3.industry, "Fintech")
        self.assertFalse(Industry.objects.filter(name="Cold Chain").exists())
        child.refresh_from_db()
        fintech.refresh_from_db()
        self.assertEqual(child.parent_id, fintech.pk)
        self.assertEqual(fintech.preferred_domains, ["source.example"])
        self.assertIn("dated industry reports", fintech.research_instructions)

        from industry_knowledge.services import industry_for_label, sync_industries_from_deals
        imported = Deal.objects.create(title="Imported after merge", industry=" cold  chain ")
        sync_industries_from_deals()
        imported.refresh_from_db()
        self.assertEqual(imported.industry, fintech.name)
        self.assertEqual(industry_for_label("COLD CHAIN"), fintech)
        self.assertFalse(Industry.objects.filter(name__iexact="Cold Chain").exists())

        provenance = DealFieldProvenance.objects.filter(deal=self.deal3, field_name="industry").first()
        self.assertIsNotNone(provenance)
        self.assertEqual(provenance.previous_value, "Cold Chain")
        self.assertEqual(provenance.value, "Fintech")

    @patch("ai_orchestrator.services.search_provider.SearXNGProviderService")
    def test_failed_industry_search_preserves_saved_results(self, provider):
        from industry_knowledge.models import Industry, IndustryNewsArticle
        industry = Industry.objects.create(name="Failure fixture")
        IndustryNewsArticle.objects.create(industry=industry, title="Saved publication", url="https://example.test/a")
        provider.return_value.last_status = "planning_failed"
        provider.return_value.search_results.return_value = []
        response = self.client.post(f"/api/industry-knowledge/industries/{industry.id}/pull-news/")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(industry.news_articles.count(), 1)

    @patch("ai_orchestrator.services.search_provider.SearXNGProviderService.search_results")
    def test_pull_industry_news(self, mock_search):
        mock_search.return_value = [{
            "title": "Fintech growth in India accelerates",
            "url": "https://example.com/fintech-growth",
            "snippet": "Venture funding increased this quarter.",
            "published_date": "2026-09-01T10:00:00Z",
        }]
        self.client.get("/api/industry-knowledge/industries/")
        from industry_knowledge.models import Industry
        fintech = Industry.objects.get(name="Fintech")

        response = self.client.post(f"/api/industry-knowledge/industries/{fintech.id}/pull-news/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.data), 1)
        self.assertEqual(response.data[0]["title"], "Fintech growth in India accelerates")

    @patch("industry_knowledge.tasks.refresh_industry_research.delay")
    def test_selecting_industry_queues_background_research(self, delay):
        self.client.get("/api/industry-knowledge/industries/")
        from industry_knowledge.models import Industry
        fintech = Industry.objects.get(name="Fintech")

        response = self.client.post(f"/api/industry-knowledge/industries/{fintech.id}/start-research/")

        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.data["status"], "QUEUED")
        delay.assert_called_once_with(str(fintech.id))

    @patch("industry_knowledge.tasks.generate_industry_summary.delay")
    def test_umbrella_summary_is_queued_explicitly(self, delay):
        self.client.get("/api/industry-knowledge/industries/")
        from industry_knowledge.models import Industry
        umbrella = Industry.objects.get(name="Financial Services")

        response = self.client.post(f"/api/industry-knowledge/industries/{umbrella.id}/generate-summary/")

        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.data["status"], "QUEUED")
        delay.assert_called_once_with(str(umbrella.id))

    def test_web_result_can_be_deleted_from_umbrella_industry(self):
        self.client.get("/api/industry-knowledge/industries/")
        from industry_knowledge.models import Industry, IndustryNewsArticle

        financial_services = Industry.objects.get(name="Financial Services")
        fintech = Industry.objects.get(name="Fintech")
        article = IndustryNewsArticle.objects.create(
            industry=fintech,
            title="Fintech market report",
            url="https://example.com/fintech-report",
            category=IndustryNewsArticle.Category.REPORT,
        )

        response = self.client.delete(
            f"/api/industry-knowledge/industries/{financial_services.id}/news-articles/{article.id}/"
        )

        self.assertEqual(response.status_code, 204)
        self.assertFalse(IndustryNewsArticle.objects.filter(id=article.id).exists())


class IndustryFeedbackWorkflowsTests(TestCase):
    def setUp(self):
        from .models import Industry
        self.user = User.objects.create_user(username="feedback-analyst")
        self.profile = Profile.objects.create(user=self.user, name="Feedback analyst", email="feedback-analyst@example.com")
        self.industry = Industry.objects.create(name="Healthcare")
        self.client = APIClient()
        self.client.force_authenticate(self.user)

    def test_transaction_import_upserts_and_rejects_invalid_batch_atomically(self):
        from .models import IndustryNewsArticle
        endpoint = f"/api/industry-knowledge/industries/{self.industry.id}/transactions/"
        records = [{"title": "Hospital acquisition", "url": "https://example.com/acquisition", "summary": "Acquired in 2020"}]
        self.assertEqual(self.client.post(endpoint, {"records": records}, format="json").status_code, 201)
        records[0]["summary"] = "Updated transaction amount"
        self.assertEqual(self.client.post(endpoint, {"records": records}, format="json").status_code, 201)
        self.assertEqual(IndustryNewsArticle.objects.count(), 1)
        self.assertEqual(IndustryNewsArticle.objects.get().category, "TRANSACTION")
        self.assertEqual(IndustryNewsArticle.objects.get().summary, "Updated transaction amount")
        records += [{"title": "Invalid source", "url": "javascript:alert(1)"}]
        self.assertEqual(self.client.post(endpoint, {"records": records}, format="json").status_code, 400)
        self.assertEqual(IndustryNewsArticle.objects.count(), 1)

    def test_analyst_can_save_persistent_source_preferences(self):
        endpoint = f"/api/industry-knowledge/industries/{self.industry.id}/"
        response = self.client.patch(endpoint, {"preferred_domains": ["https://O3Capital.com/research"], "research_instructions": "Prefer recent Indian sector reports"}, format="json")
        self.assertEqual(response.status_code, 200, response.data)
        self.industry.refresh_from_db()
        self.assertEqual(self.industry.preferred_domains, ["o3capital.com"])
        self.assertEqual(self.industry.research_instructions, "Prefer recent Indian sector reports")
        self.assertEqual(self.client.patch(endpoint, {"preferred_domains": ["localhost"]}, format="json").status_code, 400)

    @patch("industry_knowledge.tasks.generate_industry_summary.delay")
    def test_subindustry_has_own_summary_action(self, enqueue):
        from .models import Industry
        child = Industry.objects.create(name="Hospitals", parent=self.industry)
        response = self.client.post(f"/api/industry-knowledge/industries/{child.id}/generate-summary/")
        self.assertEqual(response.status_code, 202)
        enqueue.assert_called_once_with(str(child.id))

    def test_report_upload_rejects_empty_and_unsupported_files(self):
        from django.core.files.uploadedfile import SimpleUploadedFile
        endpoint = f"/api/industry-knowledge/industries/{self.industry.id}/upload-document/"
        self.assertEqual(self.client.post(endpoint, {"file": SimpleUploadedFile("empty.pdf", b"")}).status_code, 400)
        self.assertEqual(self.client.post(endpoint, {"file": SimpleUploadedFile("unknown.exe", b"binary")}).status_code, 400)

    def test_saved_preferences_guide_deal_report_search(self):
        from deals.services.research_discovery import ResearchDiscoveryService
        self.industry.preferred_domains = ["o3capital.com"]
        self.industry.research_instructions = "Prefer Indian filings"
        self.industry.save()
        search = Mock()
        search.search_many.return_value = []
        deal = Deal.objects.create(title="Hospital", industry="Healthcare")
        service = ResearchDiscoveryService(search_service=search)
        service.discover(deal=deal)
        queries = search.search_many.call_args.args[0]
        self.assertTrue(any("site:o3capital.com" in query for query in queries))
        self.assertTrue(any("Prefer Indian filings" in query for query in queries))

    @patch("ai_orchestrator.services.runtime.AIRuntimeService.get_text_model", return_value="test-model")
    @patch("ai_orchestrator.services.embedding_processor.EmbeddingService")
    @patch("ai_orchestrator.services.llm_providers.VLLMProviderService")
    def test_shared_summary_uses_shared_calls_and_excludes_restricted_calls(self, provider, embeddings, _model):
        import json
        from .tasks import generate_industry_summary
        deal = Deal.objects.create(title="Hospital", industry="Healthcare")
        for visibility, body in [("INTERNAL", "PUBLIC INDUSTRY INSIGHT"), ("RESTRICTED", "SECRET CALL INSIGHT")]:
            note = MeetingNote.objects.create(title=visibility, body=body, is_indexed=True, created_by=self.profile)
            KnowledgeDocument.objects.create(kind="TRANSCRIPT", title=visibility, meeting_note=note, sector="Healthcare", visibility=visibility, confidentiality="Internal", published_by=self.profile)
            if visibility == "RESTRICTED":
                embeddings.return_value.search_global_chunks.return_value = [Mock(source_id=str(note.id), source_type="meeting_note", content=body, deal=deal)]
        provider.return_value.execute_standard.return_value = {"response": json.dumps({"market_size": "Not established", "growth_rate": "Not established", "overview": "Evidence summary", "context": "IA considerations"})}
        result = generate_industry_summary(str(self.industry.id))
        prompt = provider.return_value.execute_standard.call_args.args[0]["prompt"]
        self.assertIn("PUBLIC INDUSTRY INSIGHT", prompt)
        self.assertNotIn("SECRET CALL INSIGHT", prompt)
        self.assertEqual(result["industry_calls"], 1)
        self.assertEqual(result["semantic_matches"], 0)
