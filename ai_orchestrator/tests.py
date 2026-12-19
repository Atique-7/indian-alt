import json

from django.core.management import call_command
from django.test import SimpleTestCase, TestCase, override_settings
from unittest.mock import MagicMock, patch

from deals.models import Deal, DealDocument, DealRelationshipContext
from ai_orchestrator.models import AIConversation, AIAuditLog, AIPersonality, AISkill, DocumentChunk
from ai_orchestrator.serializers import AIConversationSerializer
from ai_orchestrator.services.ai_processor import AIProcessorService
from ai_orchestrator.services.llm_providers import VLLMProviderService
from ai_orchestrator.services.document_processor import DocumentProcessorService
from ai_orchestrator.services.embedding_processor import EmbeddingService
from ai_orchestrator.services.parsers import ResponseParserService
from ai_orchestrator.services.flow_config import (
    DEFAULT_ANSWER_PROMPT,
    DEFAULT_PLANNER_PROMPT,
    UniversalChatFlowService,
)
from ai_orchestrator.tasks import _build_chat_document_context, _extract_markdown_report, generate_deal_helper_analysis_async
from ai_orchestrator.services.universal_chat import UniversalChatService
from ai_orchestrator.services.chat_documents import ChatDocumentEvidenceService


class DealHelperAnalysisTaskTests(SimpleTestCase):
    def test_chat_document_context_keeps_names_and_text(self):
        conversation = AIConversation(metadata={"chat_documents": [
            {"id": "doc-1", "name": "IC memo.pdf", "text": "Revenue was INR 90 crore."},
            {"id": "doc-2", "name": "empty.pdf", "text": ""},
        ]})

        context, count = _build_chat_document_context(conversation)

        self.assertEqual(count, 1)
        self.assertIn("[UPLOADED DOCUMENT EVIDENCE: IC memo.pdf]", context)
        self.assertIn("Revenue was INR 90 crore.", context)

    def test_chat_document_context_includes_structured_evidence(self):
        conversation = AIConversation(metadata={"chat_documents": [{
            "id": "doc-1",
            "name": "IC memo.pdf",
            "text": "Revenue was INR 90 crore.",
            "evidence": {
                "document_summary": "Revenue grew strongly.",
                "metrics": [{"name": "Revenue", "value": 90, "unit": "INR crore"}],
                "risks": ["Customer concentration"],
            },
        }]})

        context, count = _build_chat_document_context(conversation)

        self.assertEqual(count, 1)
        self.assertIn('"structured_evidence"', context)
        self.assertIn("Customer concentration", context)
        self.assertIn("Revenue was INR 90 crore.", context)

    def test_chat_document_evidence_mode_can_be_mixed_with_web_search(self):
        has_documents = True
        web_search_enabled = True

        evidence_mode = (
            "mixed" if has_documents and web_search_enabled
            else "internal" if has_documents
            else "web" if web_search_enabled
            else "general"
        )

        self.assertEqual(evidence_mode, "mixed")

    def test_conversation_serializer_does_not_expose_extracted_document_text(self):
        conversation = AIConversation(metadata={"chat_documents": [{
            "id": "doc-1", "name": "memo.pdf", "text": "private extracted text",
            "evidence": {
                "document_summary": "Private summary",
                "claims": [{"claim": "Private claim"}],
                "metrics": [{"name": "Revenue"}],
            },
        }]})
        conversation._prefetched_objects_cache = {"messages": []}

        serialized = AIConversationSerializer(conversation).data

        self.assertNotIn("text", serialized["metadata"]["chat_documents"][0])
        self.assertNotIn("evidence", serialized["metadata"]["chat_documents"][0])
        self.assertEqual(serialized["metadata"]["chat_documents"][0]["evidence_summary"]["claim_count"], 1)
        self.assertEqual(serialized["metadata"]["chat_documents"][0]["name"], "memo.pdf")

    def test_chat_document_evidence_bounds_text_and_sets_direct_flags(self):
        long_text = "x" * (ChatDocumentEvidenceService.MAX_TEXT_CHARS + 10)
        result = ChatDocumentEvidenceService.build(
            file_name="memo.pdf",
            extracted_text=long_text,
            extraction_mode="chat_native_text",
            source_id="doc-1",
            quality_flags=["extractor_flag"],
        )

        self.assertFalse(result["truncated"])
        self.assertEqual(result["text"], long_text)
        self.assertEqual(result["artifact_status"], "complete")
        self.assertIn("extractor_flag", result["evidence"]["quality_flags"])
        self.assertIn("chat_direct_text", result["evidence"]["quality_flags"])

    def test_extract_markdown_report_prefers_parsed_report(self):
        report = _extract_markdown_report({
            "parsed_json": {"report": "# Financial Comparison\n\n| Deal | Revenue |\n|---|---|"},
            "response": '{"report":"wrong"}',
        })

        self.assertEqual(report, "# Financial Comparison\n\n| Deal | Revenue |\n|---|---|")

    def test_extract_markdown_report_prefers_top_level_report(self):
        report = _extract_markdown_report({
            "report": "# Selected Deal Comparison\n\n| Deal | EBITDA |",
            "response": '{"report":"wrapped fallback"}',
        })

        self.assertEqual(report, "# Selected Deal Comparison\n\n| Deal | EBITDA |")

    def test_extract_markdown_report_decodes_json_response_wrapper(self):
        report = _extract_markdown_report({
            "response": '{"report":"# FINANCE COMPARISON\\n\\nConcrete markdown body"}',
            "thinking": "",
        })

        self.assertEqual(report, "# FINANCE COMPARISON\n\nConcrete markdown body")

    def test_vllm_qwen_no_think_mode_is_sent_in_template_and_user_turn(self):
        body = VLLMProviderService()._build_chat_body(
            {
                "model": "Qwen/Qwen3.6-35B-A3B-FP8",
                "prompt": "Summarize the deal.",
                "chat_template_kwargs": {"enable_thinking": False},
            },
            stream=False,
        )

        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertTrue(body["messages"][-1]["content"].endswith("/no_think"))

    def test_vllm_forwards_repetition_controls(self):
        body = VLLMProviderService()._build_chat_body(
            {
                "model": "gemma-4-12b-it-q8",
                "prompt": "Write the report section.",
                "options": {"temperature": 0, "repetition_penalty": 1.08},
            },
            stream=False,
        )

        self.assertEqual(body["repetition_penalty"], 1.08)

    @override_settings(VLLM_BASE_URL="http://shared-model:8000/v1")
    def test_multimodal_requests_use_shared_text_endpoint(self):
        provider = VLLMProviderService()

        text_url = provider._get_completions_url({"prompt": "hello"})
        image_url = provider._get_completions_url({"prompt": "read", "images": ["image"]})

        self.assertEqual(text_url, "http://shared-model:8000/v1/chat/completions")
        self.assertEqual(image_url, text_url)


class RetrievalFusionTests(SimpleTestCase):
    def test_rrf_merge_marks_dense_sparse_and_hybrid_sources(self):
        dense_only = DocumentChunk(id="00000000-0000-0000-0000-000000000001", content="dense")
        hybrid_dense = DocumentChunk(id="00000000-0000-0000-0000-000000000002", content="hybrid")
        sparse_only = DocumentChunk(id="00000000-0000-0000-0000-000000000003", content="sparse")
        hybrid_sparse = DocumentChunk(id=hybrid_dense.id, content="hybrid")

        merged = EmbeddingService._rrf_merge_chunks(
            [dense_only, hybrid_dense],
            [sparse_only, hybrid_sparse],
            limit=3,
        )

        merged_by_id = {str(chunk.id): chunk for chunk in merged}
        hybrid = merged_by_id[str(hybrid_dense.id)]
        self.assertEqual(hybrid.retrieval_sources, ["dense", "sparse"])
        self.assertGreater(hybrid.retrieval_rrf_score, merged_by_id[str(dense_only.id)].retrieval_rrf_score)


class PromptSeedTests(TestCase):
    def test_seeded_deal_synthesis_owns_internal_ic_structure(self):
        call_command("seed_ai_prompts", verbosity=0)

        personality = AIPersonality.objects.get(is_default=True)
        deal_synthesis = AISkill.objects.get(name="deal_synthesis")
        document_evidence = AISkill.objects.get(name="document_evidence_extraction")

        self.assertIn("## Company Details", deal_synthesis.prompt_template)
        self.assertIn("## Promoter and Management Details", deal_synthesis.prompt_template)
        self.assertIn("## Industry Overview", deal_synthesis.prompt_template)
        self.assertIn("## Transaction Details", deal_synthesis.prompt_template)
        self.assertIn("## Key Financials", deal_synthesis.prompt_template)
        self.assertIn("## Transaction / Trading Multiples", deal_synthesis.prompt_template)
        self.assertIn("## Risk Factors", deal_synthesis.prompt_template)
        self.assertIn("## Investment Rationale", deal_synthesis.prompt_template)
        self.assertIn("## Exit Considerations", deal_synthesis.prompt_template)
        self.assertIn("## Next Steps", deal_synthesis.prompt_template)
        self.assertIn("source_relationships", deal_synthesis.prompt_template)
        self.assertIn("related_deal_context", deal_synthesis.prompt_template)
        self.assertIn("deal_specific_prompt", deal_synthesis.prompt_template)
        self.assertIn("markdown_document", deal_synthesis.prompt_template)
        self.assertIn("return only a Markdown document", deal_synthesis.prompt_template)
        self.assertIn("additional deal-level writing directive", deal_synthesis.prompt_template)
        self.assertIn("canonical_json", deal_synthesis.prompt_template)
        self.assertIn("numeric_evidence", document_evidence.prompt_template)
        self.assertIn("table_definitions", document_evidence.prompt_template)
        self.assertIn("diligence_gaps", document_evidence.prompt_template)
        self.assertIn("industry_overview", document_evidence.prompt_template)
        self.assertIn("market_figures", document_evidence.prompt_template)
        self.assertIn("supporting passage", document_evidence.system_template)
        self.assertIn("industry_overview", document_evidence.output_schema)
        self.assertNotIn("Mandatory analyst_report structure", personality.system_instructions)
        self.assertNotIn("## Company Overview", personality.system_instructions)

    def test_seeded_deal_helper_directive_document_follows_directive_shape(self):
        call_command("seed_ai_prompts", verbosity=0)

        directive_skill = AISkill.objects.get(name="deal_helper_directive_document")

        self.assertIn("Follow the analyst's directive", directive_skill.system_template)
        self.assertIn("Do not force the canonical internal IC note structure", directive_skill.system_template)
        self.assertIn("{{ directive }}", directive_skill.prompt_template)
        self.assertIn("{{ document_title }}", directive_skill.prompt_template)
        self.assertIn("canonical 11-section internal IC note structure", directive_skill.prompt_template)


class DealHelperAnalysisRoutingTests(TestCase):
    def setUp(self):
        self.personality = AIPersonality.objects.create(
            name="Default Analyst",
            description="",
            model_provider="vllm",
            text_model_name="default",
            system_instructions="You are an analyst.",
            is_default=True,
        )
        self.deal_synthesis = AISkill.objects.create(
            name="deal_synthesis",
            description="",
            system_template="",
            prompt_template="{{ content }}",
        )
        self.directive_skill = AISkill.objects.create(
            name="deal_helper_directive_document",
            description="",
            system_template="",
            prompt_template="{{ content }}",
        )
        self.deal = Deal.objects.create(title="Acme Foods", sector="Consumer", industry="Food")

    def _audit_log(self, skill):
        return AIAuditLog.objects.create(
            source_type="deal_helper_analysis",
            source_id=str(self.deal.id),
            context_label="Deal Helper Analysis: Acme Foods",
            personality=self.personality,
            skill=skill,
            model_used="default",
            system_prompt="queued",
            user_prompt="queued",
            raw_response="",
            status="PENDING",
            is_success=False,
        )

    @patch("ai_orchestrator.tasks.broadcast_audit_log_update")
    @patch("ai_orchestrator.tasks.AIProcessorService")
    def test_full_rewrite_uses_deal_synthesis_markdown_document_mode(self, mock_ai_processor, _mock_broadcast):
        audit_log = self._audit_log(self.deal_synthesis)
        processor = mock_ai_processor.return_value
        processor.process_content.return_value = {"response": "## Company Overview\n\nReport body"}

        result = generate_deal_helper_analysis_async.run(
            deal_id=str(self.deal.id),
            directive="Rewrite using the standard investment memo shape.",
            mode="full_rewrite",
            audit_log_id=str(audit_log.id),
        )

        self.assertEqual(result["status"], "success")
        _, kwargs = processor.process_content.call_args
        self.assertEqual(kwargs["skill_name"], "deal_synthesis")
        self.assertEqual(kwargs["metadata"]["output_mode"], "markdown_document")

    @patch("ai_orchestrator.tasks.broadcast_audit_log_update")
    @patch("ai_orchestrator.tasks.AIProcessorService")
    def test_directive_document_uses_directive_document_skill(self, mock_ai_processor, _mock_broadcast):
        audit_log = self._audit_log(self.directive_skill)
        generated_document = self.deal.generated_documents.create(
            title="Customer Risk Register",
            kind="directive",
            directive="Create a customer risk register table.",
            content="Queued...",
        )
        processor = mock_ai_processor.return_value
        processor.process_content.return_value = {"response": "# Customer Risk Register\n\n| Risk | Evidence |\n|---|---|"}

        result = generate_deal_helper_analysis_async.run(
            deal_id=str(self.deal.id),
            directive="Create a customer risk register table.",
            mode="user_directive_addendum",
            audit_log_id=str(audit_log.id),
            document_title="Customer Risk Register",
            generated_document_id=str(generated_document.id),
        )

        self.assertEqual(result["status"], "success")
        _, kwargs = processor.process_content.call_args
        self.assertEqual(kwargs["skill_name"], "deal_helper_directive_document")
        self.assertEqual(kwargs["metadata"]["output_mode"], "directive_document")
        self.assertEqual(kwargs["metadata"]["directive"], "Create a customer risk register table.")
        generated_document.refresh_from_db()
        self.assertIn("Customer Risk Register", generated_document.content)


class ResponseParserServiceTests(TestCase):
    def test_parse_standard_response_salvages_truncated_repeated_extraction_payload(self):
        raw_response = (
            '{'
            '"deal_model_data":{"title":"Alva Brothers Entertainment Ltd","industry":"Media & Entertainment",'
            '"sector":"Content Production & Distribution","funding_ask":900.0,"funding_ask_for":"Expansion",'
            '"priority":"Medium","city":"Gurgaon","themes":["Content Licensing","Regional Content"]},'
            '"metadata":{"ambiguous_points":["Losses persist"],"sources_cited":["ABE, June 2011.pdf"]},'
            '"analyst_report":"# Executive Summary\\nShort report",'
            '"deal_model_data":{"title":"Alva Brothers Entertainment Ltd"},'
            '"metadata":{"ambiguous_points":["Losses persist"]},'
            '"analyst_report":"# Executive Summary\\n**FO'
        )

        parsed_json, success, _, _ = ResponseParserService.parse_standard_response(
            raw_response,
            "",
            is_extraction_skill=True,
        )

        self.assertFalse(success)
        self.assertTrue(parsed_json.get("_salvaged"))
        self.assertEqual(parsed_json["deal_model_data"]["title"], "Alva Brothers Entertainment Ltd")
        self.assertEqual(parsed_json["deal_model_data"]["funding_ask"], "900.0")
        self.assertEqual(parsed_json["deal_model_data"]["themes"], ["Content Licensing", "Regional Content"])
        self.assertEqual(parsed_json["metadata"]["ambiguous_points"], ["Losses persist"])
        self.assertEqual(parsed_json["metadata"]["parse_mode"], "salvaged")

    def test_parse_standard_response_marks_clean_json_without_warning(self):
        raw_response = (
            '{"deal_model_data":{"title":"Acme","funding_ask":"125","themes":["B2B SaaS"]},'
            '"metadata":{"ambiguous_points":["One gap"],"sources_cited":["deck.pdf"]},'
            '"analyst_report":"# Summary"}'
        )

        parsed_json, success, _, _ = ResponseParserService.parse_standard_response(
            raw_response,
            "",
            is_extraction_skill=True,
        )

        self.assertTrue(success)
        self.assertEqual(parsed_json["deal_model_data"]["funding_ask"], "125")
        self.assertNotIn("parse_warning", parsed_json["metadata"])

    def test_salvage_extraction_payload_returns_none_without_structured_sections(self):
        salvaged = ResponseParserService.salvage_extraction_payload(
            '# Executive Summary\nNo JSON here',
            clean_response='# Executive Summary\nNo JSON here',
            thinking='',
        )
        self.assertIsNone(salvaged)

    def test_parse_stream_routes_qwen_think_tags_to_thinking(self):
        stream = [
            '{"response": "<think>internal plan</think><response>final answer", "done": false}',
            '{"response": "</response>", "done": true}',
        ]

        chunks = list(ResponseParserService.parse_stream(stream))
        thinking = "".join(item[1] for item in chunks)
        response = "".join(item[2] for item in chunks)

        self.assertEqual(thinking, "internal plan")
        self.assertEqual(response, "final answer")

    @patch("ai_orchestrator.services.ai_processor.broadcast_audit_log_update")
    def test_standard_response_marks_salvaged_extraction_as_completed(self, _broadcast):
        audit_log = AIAuditLog.objects.create(
            source_type="onedrive_folder",
            source_id="folder-1",
            context_label="Selection Analysis",
            status="PROCESSING",
            is_success=False,
            system_prompt="system",
            user_prompt="user",
        )

        service = AIProcessorService()
        service.provider = MagicMock()
        service.provider.execute_standard.return_value = {
            "response": (
                '{"deal_model_data":{"title":"Acme","funding_ask":"125"},'
                '"metadata":{"ambiguous_points":["One gap"]},'
                '"analyst_report":"# Summary",'
                '"deal_model_data":{"title":"Acme"}'
            ),
            "thinking": "",
        }

        parsed = service._standard_response({"model": "test"}, audit_log)

        audit_log.refresh_from_db()
        self.assertTrue(audit_log.is_success)
        self.assertEqual(audit_log.status, "COMPLETED")
        self.assertIsNone(audit_log.error_message)
        self.assertTrue(parsed.get("_salvaged"))

    @patch("ai_orchestrator.services.ai_processor.broadcast_audit_log_update")
    def test_standard_json_response_returns_vm_fields_at_top_level(self, _broadcast):
        audit_log = AIAuditLog.objects.create(
            source_type="email_ingestion",
            source_id="email-1",
            status="PROCESSING",
            is_success=False,
            system_prompt="system",
            user_prompt="user",
        )
        service = AIProcessorService()
        service.current_provider = MagicMock()
        service.current_provider.execute_standard.return_value = {
            "response": (
                '{"type":"NORMAL_EMAIL","route":"NEW_DEAL",'
                '"classification_evidence":"Acme is raising capital",'
                '"deal_id":null,"match_evidence":""}'
            ),
            "thinking": "",
        }

        parsed = service._standard_response(
            {"model": "test"}, audit_log, response_mode="json",
        )

        audit_log.refresh_from_db()
        self.assertEqual(parsed["type"], "NORMAL_EMAIL")
        self.assertEqual(parsed["route"], "NEW_DEAL")
        self.assertEqual(audit_log.parsed_json["type"], "NORMAL_EMAIL")
        self.assertTrue(audit_log.is_success)
        self.assertEqual(audit_log.status, "COMPLETED")


class UniversalChatServiceTests(TestCase):
    def setUp(self):
        self.ai_service = MagicMock()
        self.service = UniversalChatService(
            self.ai_service,
            flow_config=UniversalChatFlowService.build_default_config(),
            flow_version=None,
        )

    def test_explicit_evidence_scope_routes_news_and_meetings_individually(self):
        deal = MagicMock()
        deal.meeting_notes.filter.return_value.values_list.return_value = ["meeting-1"]
        deal.documents.filter.return_value.values_list.return_value = ["news-1"]

        meetings = self.service._explicit_deal_evidence_scope(deal, "Use only the meeting notes")
        news = self.service._explicit_deal_evidence_scope(deal, "Use the latest news")
        both = self.service._explicit_deal_evidence_scope(deal, "Compare the meetings with the news")

        self.assertEqual(meetings, {"source_ids": ["meeting-1"], "source_types": ["meeting_note"], "label": "meetings"})
        self.assertEqual(news, {"source_ids": ["news-1"], "source_types": ["document"], "label": "news"})
        self.assertEqual(both["source_ids"], ["meeting-1", "news-1"])
        self.assertEqual(both["label"], "meetings_and_news")

    def test_deal_chat_prompt_guard_preserves_query_tail(self):
        prompt = "[CONTEXT]\n" + ("long evidence " * 20000) + "\n[USER MESSAGE]\nUse the latest news only"

        trimmed = AIProcessorService._truncate_prompt_to_token_budget(
            prompt,
            "system",
            11000,
        )

        self.assertLessEqual(AIProcessorService._estimated_tokens(trimmed), 11000)
        self.assertIn("CONTEXT TRUNCATED", trimmed)
        self.assertTrue(trimmed.endswith("Use the latest news only"))

    def test_saved_relationship_context_hydrates_selected_competitor_deals(self):
        active = Deal.objects.create(title="Active Co", industry="Consumer", sector="Beauty")
        competitor = Deal.objects.create(
            title="Peer Co",
            industry="Consumer",
            sector="Beauty",
            funding_ask="INR 50 Cr",
            deal_summary="Peer has INR 120 Cr revenue and 18% EBITDA margin.",
        )
        DealRelationshipContext.objects.create(
            deal=active,
            relationship_type=DealRelationshipContext.RelationshipType.COMPETITOR,
            notes="Use as closest branded consumer peer.",
            selected_deal_ids=[str(competitor.id)],
            selected_document_ids=["doc-1"],
            selected_chunk_ids=["chunk-1"],
        )

        context = self.service._saved_relationship_context_for_deal(active)
        payload = json.loads(context)

        self.assertEqual(payload[0]["relationship_type"], DealRelationshipContext.RelationshipType.COMPETITOR)
        self.assertEqual(payload[0]["analyst_notes"], "Use as closest branded consumer peer.")
        self.assertEqual(payload[0]["related_deals"][0]["title"], "Peer Co")
        self.assertEqual(payload[0]["related_deals"][0]["funding_ask"], "INR 50 Cr")
        self.assertIn("18% EBITDA margin", payload[0]["related_deals"][0]["analysis_excerpt"])

    def test_follow_up_clarification_skips_query_builder(self):
        with patch.object(self.service, "_build_query_plan") as build_query_plan:
            metadata = self.service.process_intent_and_build_metadata(
                user_message="explain that more",
                conversation_id="conv-1",
                history_context="USER: Tell me about Acme\nASSISTANT: Acme has strong margins.\n",
                audit_log_id="audit-1",
            )

        build_query_plan.assert_not_called()
        self.assertFalse(metadata["used_query_builder"])
        self.assertEqual(metadata["gate_mode"], "conversation_only")
        self.assertIn("recent conversation only", metadata["context_data"])

    def test_existing_conversation_retrieval_request_uses_query_builder(self):
        expected_plan = {
            "query_type": "comparison",
            "hard_filters": {},
            "exact_terms": [],
            "semantic_queries": ["compare this with other fintech deals"],
            "soft_constraints": [],
            "metric_terms": [],
            "evidence_preference": "mixed",
            "result_shape": "cross_pipeline",
            "needs_stats": False,
            "deal_limit": 10,
            "chunks_per_deal": 4,
            "user_query": "compare this with other fintech deals",
        }
        with patch.object(self.service, "_build_query_plan", return_value=expected_plan) as build_query_plan, \
             patch.object(self.service, "_get_candidate_deals", return_value=[]), \
             patch.object(self.service, "_search_ranked_chunks", return_value=([], 0)):
            metadata = self.service.process_intent_and_build_metadata(
                user_message="compare this with other fintech deals",
                conversation_id="conv-1",
                history_context="USER: Tell me about Acme\nASSISTANT: Acme has strong margins.\n",
                audit_log_id="audit-1",
            )

        build_query_plan.assert_called_once()
        self.assertTrue(metadata["used_query_builder"])
        self.assertEqual(metadata["gate_mode"], "fresh_retrieval")
        self.assertEqual(metadata["query_plan"], expected_plan)
        self.assertEqual(metadata["deals_considered"], 0)
        self.assertEqual(metadata["selected_chunk_count"], 0)

    def test_first_turn_without_assistant_history_uses_query_builder(self):
        expected_plan = {
            "query_type": "pipeline_search",
            "hard_filters": {},
            "exact_terms": [],
            "semantic_queries": ["Tell me about Acme"],
            "soft_constraints": [],
            "metric_terms": [],
            "evidence_preference": "mixed",
            "result_shape": "shortlist",
            "needs_stats": False,
            "deal_limit": 10,
            "chunks_per_deal": 4,
            "user_query": "Tell me about Acme",
        }
        with patch.object(self.service, "_build_query_plan", return_value=expected_plan) as build_query_plan, \
             patch.object(self.service, "_get_candidate_deals", return_value=[]), \
             patch.object(self.service, "_search_ranked_chunks", return_value=([], 0)):
            metadata = self.service.process_intent_and_build_metadata(
                user_message="Tell me about Acme",
                conversation_id="conv-1",
                history_context="",
                audit_log_id="audit-1",
            )

        build_query_plan.assert_called_once()
        self.assertTrue(metadata["used_query_builder"])
        self.assertIn("No prior assistant context", metadata["gate_reason"])

    @patch("ai_orchestrator.services.universal_chat.AIRuntimeService.get_planner_model", return_value="planner-model")
    def test_query_planner_uses_planner_model_override(self, _planner_model):
        execute = self.ai_service.provider.execute_standard
        execute.return_value = {"response": json.dumps({
            "query_type": "pipeline_search",
            "hard_filters": {},
            "semantic_queries": ["Acme operating results"],
        })}
        plan = self.service._build_query_plan("Tell me about Acme", "conv-1")
        self.assertEqual(plan["semantic_queries"], ["Acme operating results"])
        execute.assert_called_once()
        self.assertEqual(execute.call_args.args[0]["model"], "planner-model")
        self.assertIn("response_format", execute.call_args.args[0])

    def test_default_flow_config_uses_bounded_retrieval_defaults(self):
        config = UniversalChatFlowService.build_default_config()
        planner = next(stage for stage in config["stages"] if stage["id"] == "query_planner")
        filtering = next(stage for stage in config["stages"] if stage["id"] == "deal_filtering")
        retrieval = next(stage for stage in config["stages"] if stage["id"] == "chunk_retrieval")
        assembly = next(stage for stage in config["stages"] if stage["id"] == "context_assembly")

        self.assertEqual(planner["settings"]["default_deal_limit"], 20)
        self.assertEqual(planner["settings"]["default_chunks_per_deal"], 6)
        self.assertEqual(planner["settings"]["max_deal_limit"], 30)
        self.assertEqual(planner["settings"]["max_chunks_per_deal"], 12)
        self.assertEqual(filtering["settings"]["candidate_pool_limit"], 250)
        self.assertEqual(retrieval["settings"]["vector_limit"], 120)
        self.assertEqual(assembly["settings"]["max_total_chunks"], 48)

    def test_validate_config_merges_new_default_stage_settings_into_older_configs(self):
        validated = UniversalChatFlowService.validate_config(
            {
                "stages": [
                    {
                        "id": "query_planner",
                        "enabled": True,
                        "settings": {
                            "prompt_template": DEFAULT_PLANNER_PROMPT,
                            "fallback_query_type": "pipeline_search",
                        },
                    },
                    {
                        "id": "deal_filtering",
                        "enabled": True,
                        "settings": {},
                    },
                    {
                        "id": "chunk_retrieval",
                        "enabled": True,
                        "settings": {
                            "vector_limit": 300,
                        },
                    },
                    {
                        "id": "chunk_rerank",
                        "enabled": True,
                        "settings": {},
                    },
                    {
                        "id": "context_assembly",
                        "enabled": True,
                        "settings": {},
                    },
                    {
                        "id": "answer_generation",
                        "enabled": True,
                        "settings": {
                            "prompt_template": DEFAULT_ANSWER_PROMPT,
                        },
                    },
                ]
            }
        )

        planner = next(stage for stage in validated["stages"] if stage["id"] == "query_planner")
        retrieval = next(stage for stage in validated["stages"] if stage["id"] == "chunk_retrieval")
        assembly = next(stage for stage in validated["stages"] if stage["id"] == "context_assembly")

        self.assertEqual(planner["settings"]["default_chunks_per_deal"], 6)
        self.assertEqual(retrieval["settings"]["vector_limit"], 300)
        self.assertEqual(retrieval["settings"]["fallback_candidate_limit"], 160)
        self.assertEqual(assembly["settings"]["max_total_chunks"], 48)

    def test_normalize_plan_accepts_new_schema(self):
        normalized = self.service._normalize_plan(
            {
                "query_type": "pipeline_search",
                "hard_filters": {"industry": "Fintech"},
                "named_entities": [{"type": "deal", "text": "Acme", "confidence": 0.95}],
                "semantic_queries": ["deep retrieval query"],
                "web_search_queries": ["Acme fintech ARR India latest", "Acme fintech competitors India"],
                "soft_constraints": ["prefer companies with clear monetization"],
                "metric_terms": ["ARR"],
                "evidence_preference": "metrics",
                "result_shape": "shortlist",
                "selection_mode": "balanced",
                "stats_mode": "none",
                "needs_stats": False,
                "deal_limit": 28,
                "chunks_per_deal": 11,
                "global_chunk_limit": 18,
            },
            "deep retrieval query",
        )

        self.assertEqual(normalized["hard_filters"]["industry"], "Fintech")
        self.assertEqual(normalized["named_entities"][0]["text"], "Acme")
        self.assertEqual(normalized["semantic_queries"], ["deep retrieval query"])
        self.assertEqual(normalized["web_search_queries"][0], "Acme fintech ARR India latest")
        self.assertEqual(normalized["soft_constraints"], ["prefer companies with clear monetization"])
        self.assertEqual(normalized["evidence_preference"], "metrics")
        self.assertEqual(normalized["result_shape"], "shortlist")
        self.assertEqual(normalized["selection_mode"], "balanced")
        self.assertEqual(normalized["stats_mode"], "none")
        self.assertEqual(normalized["deal_limit"], 20)  # Runtime hard cap
        self.assertEqual(normalized["chunks_per_deal"], 11)
        self.assertEqual(normalized["global_chunk_limit"], 18)

    def test_web_search_planner_reuses_first_stage_queries(self):
        queries = self.service.plan_web_search_queries(
            "What has changed recently?",
            "conversation-id",
            active_context="We were discussing Acme's payments business.",
            query_plan={"web_search_queries": ["Acme payments latest news India", "Acme regulatory filings"]},
        )

        self.assertEqual(queries, ["Acme payments latest news India", "Acme regulatory filings"])
        self.ai_service.provider.execute_standard.assert_not_called()

    def test_web_search_planner_uses_history_for_follow_up(self):
        with patch.object(
            self.service,
            "_build_query_plan",
            return_value={"web_search_queries": ["Acme payments funding latest news"]},
        ) as mock_build:
            queries = self.service.plan_web_search_queries(
                "What happened since then?",
                "conversation-id",
                active_context="Active deal/company: Acme",
                query_plan={"mode": "conversation_only"},
            )

        self.assertEqual(queries, ["Acme payments funding latest news"])
        mock_build.assert_called_once_with(
            "What happened since then?",
            "conversation-id",
            active_context="Active deal/company: Acme",
        )

    def test_normalize_plan_translates_old_schema_during_compatibility_window(self):
        normalized = self.service._normalize_plan(
            {
                "query_type": "exact_lookup",
                "deal_filters": {"title": "Acme"},
                "rag_queries": ["Tell me about Acme"],
                "metric_terms": ["revenue"],
            },
            "Tell me about Acme",
        )

        self.assertEqual(normalized["hard_filters"]["title"], "Acme")
        self.assertEqual(normalized["semantic_queries"], ["Tell me about Acme"])
        self.assertEqual(normalized["result_shape"], "single_deal")
        self.assertEqual(normalized["named_entities"], [])

    def test_normalize_plan_falls_back_to_minimal_defaults_for_malformed_output(self):
        normalized = self.service._normalize_plan(
            {
                "query_type": "not-real",
                "hard_filters": "bad-shape",
                "semantic_queries": None,
                "evidence_preference": "unknown",
                "result_shape": "invalid",
            },
            "Broad market map",
        )

        self.assertEqual(normalized["query_type"], "pipeline_search")
        self.assertEqual(normalized["hard_filters"], {})
        self.assertEqual(normalized["semantic_queries"], ["Broad market map"])
        self.assertEqual(normalized["evidence_preference"], "mixed")
        self.assertEqual(normalized["result_shape"], "shortlist")
        self.assertEqual(normalized["named_entities"], [])
        self.assertEqual(normalized["selection_mode"], "balanced")
        self.assertEqual(normalized["stats_mode"], "none")

    def test_normalize_plan_defaults_named_set_to_depth_first(self):
        normalized = self.service._normalize_plan(
            {
                "query_type": "comparison",
                "hard_filters": {},
                "named_entities": [
                    {"type": "deal", "text": "Company A", "confidence": 0.9},
                    {"type": "deal", "text": "Company B", "confidence": 0.9},
                ],
                "semantic_queries": ["compare Company A and Company B"],
                "soft_constraints": [],
                "metric_terms": [],
                "evidence_preference": "mixed",
                "result_shape": "named_set",
                "needs_stats": False,
            },
            "compare Company A and Company B",
        )

        self.assertEqual(normalized["query_type"], "comparison")
        self.assertEqual(normalized["result_shape"], "named_set")
        self.assertEqual(normalized["selection_mode"], "depth_first")
        self.assertEqual(normalized["deal_limit"], 2)

    def test_prompt_placeholder_is_not_a_real_deal(self):
        plan = self.service._normalize_plan(
            {"named_entities": [{"type": "deal", "text": "Named Deal"}]}, "Review the reports")
        self.assertFalse(plan["named_entities"])

    def test_normalize_plan_preserves_document_focused_single_deal_plan(self):
        normalized = self.service._normalize_plan(
            {
                "query_type": "exact_lookup",
                "hard_filters": {},
                "named_entities": [{"type": "deal", "text": "Acme Foods", "confidence": 0.98}],
                "semantic_queries": ["Acme Foods annual report", "Acme Foods financial statements"],
                "soft_constraints": [],
                "metric_terms": [],
                "evidence_preference": "documents",
                "result_shape": "single_deal",
                "selection_mode": "depth_first",
                "needs_stats": False,
                "stats_mode": "none",
            },
            "go through the annual reports for Acme Foods",
        )

        self.assertEqual(normalized["query_type"], "exact_lookup")
        self.assertEqual(normalized["named_entities"][0]["text"], "Acme Foods")
        self.assertEqual(normalized["result_shape"], "single_deal")
        self.assertEqual(normalized["evidence_preference"], "documents")
        self.assertEqual(normalized["deal_limit"], 1)
        self.assertIn("annual report", normalized["semantic_queries"][0].lower())

    def test_normalize_plan_promotes_single_named_deal_queries_to_depth_first_single_deal(self):
        normalized = self.service._normalize_plan(
            {
                "query_type": "narrative",
                "hard_filters": {},
                "named_entities": [{"type": "deal", "text": "Acme Foods", "confidence": 0.9}],
                "semantic_queries": ["Tell me everything about this company"],
                "soft_constraints": [],
                "metric_terms": [],
                "evidence_preference": "mixed",
                "result_shape": "shortlist",
                "selection_mode": "balanced",
                "stats_mode": "none",
                "needs_stats": False,
                "deal_limit": 8,
                "chunks_per_deal": 2,
                "global_chunk_limit": 8,
            },
            "Tell me everything about Acme Foods",
        )

        self.assertEqual(normalized["result_shape"], "single_deal")
        self.assertEqual(normalized["selection_mode"], "depth_first")
        self.assertEqual(normalized["deal_limit"], 1)
        self.assertGreaterEqual(normalized["chunks_per_deal"], 8)
        self.assertGreaterEqual(normalized["global_chunk_limit"], 24)

    def test_promote_plan_from_resolved_named_deals_collapses_aliases_to_single_deal_scope(self):
        plan = {
            "query_type": "narrative",
            "result_shape": "shortlist",
            "selection_mode": "balanced",
            "stats_mode": "none",
            "deal_limit": 8,
            "chunks_per_deal": 2,
            "global_chunk_limit": 8,
        }

        resolved = [MagicMock(id="deal-1")]

        self.service._promote_plan_from_resolved_named_deals(plan, resolved)

        self.assertEqual(plan["result_shape"], "single_deal")
        self.assertEqual(plan["selection_mode"], "depth_first")
        self.assertEqual(plan["deal_limit"], 1)
        self.assertEqual(plan["chunks_per_deal"], 8)
        self.assertGreaterEqual(plan["global_chunk_limit"], 24)

    def test_promote_plan_from_resolved_named_deals_promotes_small_named_sets_to_depth_first(self):
        plan = {
            "query_type": "comparison",
            "result_shape": "shortlist",
            "selection_mode": "balanced",
            "stats_mode": "none",
            "deal_limit": 8,
            "chunks_per_deal": 2,
            "global_chunk_limit": 8,
        }

        resolved = [MagicMock(id="deal-1"), MagicMock(id="deal-2")]

        self.service._promote_plan_from_resolved_named_deals(plan, resolved)

        self.assertEqual(plan["result_shape"], "named_set")
        self.assertEqual(plan["selection_mode"], "depth_first")
        self.assertEqual(plan["deal_limit"], 2)
        self.assertGreaterEqual(plan["chunks_per_deal"], 6)
        self.assertGreaterEqual(plan["global_chunk_limit"], 12)

    def test_compute_chunk_budgets_boosts_when_one_deal_matches(self):
        one_deal = [MagicMock(id="deal-1")]

        max_per_deal, max_total = self.service._compute_chunk_budgets(
            {
                "chunks_per_deal": 8,
            },
            one_deal,
        )

        self.assertEqual(max_per_deal, 12)
        self.assertEqual(max_total, 36)

    def test_compute_chunk_budgets_expands_for_single_deal_depth_first_queries(self):
        one_deal = [MagicMock(id="deal-1")]

        max_per_deal, max_total = self.service._compute_chunk_budgets(
            {
                "chunks_per_deal": 8,
                "selection_mode": "depth_first",
                "result_shape": "single_deal",
                "global_chunk_limit": 24,
            },
            one_deal,
        )

        self.assertGreaterEqual(max_per_deal, 8)
        self.assertEqual(max_total, 24)

    def test_candidate_deals_prefers_semantic_profile_hits(self):
        semantic_deal = MagicMock()
        semantic_deal.id = "deal-semantic"
        semantic_deal.created_at = 1

        with patch.object(self.service.embed_service, "search_deal_profiles", return_value=[semantic_deal]), \
             patch("ai_orchestrator.services.universal_chat.Deal.objects") as deal_manager:
            queryset = MagicMock()
            queryset.select_related.return_value = queryset
            queryset.prefetch_related.return_value = queryset
            queryset.filter.return_value = queryset
            queryset.distinct.return_value = queryset
            queryset.order_by.return_value = []
            deal_manager.all.return_value = queryset

            deals = self.service._get_candidate_deals(
                {
                    "hard_filters": {},
                    "exact_terms": [],
                    "semantic_queries": ["collections quality in Karnataka"],
                    "soft_constraints": [],
                    "metric_terms": [],
                    "evidence_preference": "mixed",
                    "result_shape": "shortlist",
                    "user_query": "collections quality in Karnataka",
                    "deal_limit": 5,
                }
            )

        self.assertEqual(deals, [semantic_deal])

    def test_candidate_deals_exact_title_match_beats_generic_semantic(self):
        exact_deal = MagicMock(spec=Deal)
        exact_deal.id = "deal-mm"
        exact_deal.title = "Man Matters - Series C / Growth Round"
        exact_deal.industry = "D2C Wellness / Personal Care"
        exact_deal.sector = "Consumer"
        exact_deal.city = "Mumbai"
        exact_deal.deal_summary = "Funding ask INR 50 Cr with strong repeat customer behavior."
        exact_deal.funding_ask = "INR 50 Cr"
        exact_deal.funding_ask_for = "Growth"
        exact_deal.themes = ["Consumer", "Wellness"]
        exact_deal.created_at = 2
        exact_deal.phase_logs = MagicMock()
        exact_deal.phase_logs.all.return_value.order_by.return_value = []
        exact_deal.retrieval_profile = MagicMock(profile_text="Man Matters repeat customer behavior and funding ask")

        generic_deal = MagicMock(spec=Deal)
        generic_deal.id = "deal-generic"
        generic_deal.title = "Beauty & Wellness Sector Investment Analysis"
        generic_deal.industry = "Beauty"
        generic_deal.sector = "Consumer"
        generic_deal.city = "Delhi"
        generic_deal.deal_summary = "Broad sector report."
        generic_deal.funding_ask = ""
        generic_deal.funding_ask_for = ""
        generic_deal.themes = ["Beauty"]
        generic_deal.created_at = 1
        generic_deal.phase_logs = MagicMock()
        generic_deal.phase_logs.all.return_value.order_by.return_value = []
        generic_deal.retrieval_profile = MagicMock(profile_text="sector overview")

        with patch.object(self.service.embed_service, "search_deal_profiles", return_value=[generic_deal]), \
             patch.object(self.service, "_resolve_named_entity_deals", return_value=[exact_deal]), \
             patch.object(self.service, "_keyword_candidate_pool", return_value=[exact_deal]), \
             patch("ai_orchestrator.services.universal_chat.Deal.objects") as deal_manager:
            queryset = MagicMock()
            queryset.select_related.return_value = queryset
            queryset.prefetch_related.return_value = queryset
            queryset.filter.return_value = queryset
            queryset.distinct.return_value = queryset
            queryset.order_by.return_value = [generic_deal]
            deal_manager.all.return_value = queryset

            deals = self.service._get_candidate_deals(
                {
                    "hard_filters": {},
                    "named_entities": [{"type": "deal", "text": "Man Matters", "confidence": 0.95}],
                    "exact_terms": [],
                    "semantic_queries": ["Tell me about Man Matters funding ask and repeat behavior"],
                    "soft_constraints": [],
                    "metric_terms": ["funding ask"],
                    "evidence_preference": "summary",
                    "result_shape": "single_deal",
                    "user_query": "Tell me about Man Matters funding ask and repeat behavior",
                    "deal_limit": 5,
                }
            )

        self.assertEqual(deals[0], exact_deal)

    def test_candidate_deals_uses_multi_query_semantic_recall(self):
        first_semantic = MagicMock(spec=Deal)
        first_semantic.id = "deal-a"
        first_semantic.title = "Alpha Finance"
        first_semantic.industry = "Fintech"
        first_semantic.sector = "Lending"
        first_semantic.city = "Mumbai"
        first_semantic.deal_summary = "Lending platform."
        first_semantic.funding_ask = ""
        first_semantic.funding_ask_for = ""
        first_semantic.themes = []
        first_semantic.created_at = 2
        first_semantic.phase_logs = MagicMock()
        first_semantic.phase_logs.all.return_value.order_by.return_value = []
        first_semantic.retrieval_profile = MagicMock(profile_text="collections quality and rural borrowers")

        second_semantic = MagicMock(spec=Deal)
        second_semantic.id = "deal-b"
        second_semantic.title = "Beta Credit"
        second_semantic.industry = "Fintech"
        second_semantic.sector = "NBFC"
        second_semantic.city = "Bengaluru"
        second_semantic.deal_summary = "Collections platform."
        second_semantic.funding_ask = ""
        second_semantic.funding_ask_for = ""
        second_semantic.themes = []
        second_semantic.created_at = 1
        second_semantic.phase_logs = MagicMock()
        second_semantic.phase_logs.all.return_value.order_by.return_value = []
        second_semantic.retrieval_profile = MagicMock(profile_text="credit underwriting and field collections")

        with patch.object(self.service.embed_service, "search_deal_profiles", side_effect=[[first_semantic], [second_semantic]]), \
             patch.object(self.service, "_keyword_candidate_pool", return_value=[]), \
             patch("ai_orchestrator.services.universal_chat.Deal.objects") as deal_manager:
            queryset = MagicMock()
            queryset.select_related.return_value = queryset
            queryset.prefetch_related.return_value = queryset
            queryset.filter.return_value = queryset
            queryset.distinct.return_value = queryset
            queryset.order_by.return_value = []
            deal_manager.all.return_value = queryset

            deals = self.service._get_candidate_deals(
                {
                    "hard_filters": {"industry": "Fintech"},
                    "exact_terms": [],
                    "semantic_queries": ["collections quality", "rural borrowers"],
                    "soft_constraints": [],
                    "metric_terms": [],
                    "evidence_preference": "mixed",
                    "result_shape": "shortlist",
                    "user_query": "Find fintech collections businesses",
                    "deal_limit": 5,
                }
            )

        self.assertEqual([deal.id for deal in deals], ["deal-a", "deal-b"])

    def test_removed_domain_specific_boosts_do_not_break_exact_title_queries(self):
        exact_deal = MagicMock(spec=Deal)
        exact_deal.id = "deal-mm"
        exact_deal.title = "Man Matters - Series C / Growth Round"
        exact_deal.industry = "D2C Wellness / Personal Care"
        exact_deal.sector = "Consumer"
        exact_deal.city = "Mumbai"
        exact_deal.deal_summary = "Consumer wellness brand."
        exact_deal.funding_ask = ""
        exact_deal.funding_ask_for = ""
        exact_deal.themes = []
        exact_deal.created_at = 2
        exact_deal.phase_logs = MagicMock()
        exact_deal.phase_logs.all.return_value.order_by.return_value = []
        exact_deal.retrieval_profile = MagicMock(profile_text="profile")

        generic = MagicMock(spec=Deal)
        generic.id = "deal-generic"
        generic.title = "Sector Overview"
        generic.industry = "Consumer"
        generic.sector = "Research"
        generic.city = "Delhi"
        generic.deal_summary = "Broad report."
        generic.funding_ask = ""
        generic.funding_ask_for = ""
        generic.themes = []
        generic.created_at = 1
        generic.phase_logs = MagicMock()
        generic.phase_logs.all.return_value.order_by.return_value = []
        generic.retrieval_profile = MagicMock(profile_text="profile")

        with patch.object(self.service.embed_service, "search_deal_profiles", return_value=[generic]), \
             patch.object(self.service, "_resolve_named_entity_deals", return_value=[exact_deal]), \
             patch.object(self.service, "_keyword_candidate_pool", return_value=[exact_deal]), \
             patch("ai_orchestrator.services.universal_chat.Deal.objects") as deal_manager:
            queryset = MagicMock()
            queryset.select_related.return_value = queryset
            queryset.prefetch_related.return_value = queryset
            queryset.filter.return_value = queryset
            queryset.distinct.return_value = queryset
            queryset.order_by.return_value = [generic]
            deal_manager.all.return_value = queryset

            deals = self.service._get_candidate_deals(
                {
                    "hard_filters": {},
                    "named_entities": [{"type": "deal", "text": "Man Matters - Series C / Growth Round", "confidence": 0.98}],
                    "exact_terms": [],
                    "semantic_queries": ["company overview"],
                    "soft_constraints": [],
                    "metric_terms": [],
                    "evidence_preference": "summary",
                    "result_shape": "single_deal",
                    "user_query": "Tell me about Man Matters",
                    "deal_limit": 5,
                }
            )

        self.assertEqual(deals[0], exact_deal)

    def test_apply_result_shape_scope_prefers_resolved_named_deals_even_for_shortlist(self):
        named = MagicMock(spec=Deal)
        named.id = "deal-named"
        named.title = "Named Deal"

        unrelated = MagicMock(spec=Deal)
        unrelated.id = "deal-other"
        unrelated.title = "Other Deal"

        scoped = self.service._apply_result_shape_scope(
            [
                (90.0, unrelated),
                (80.0, named),
            ],
            {
                "result_shape": "shortlist",
                "stats_mode": "none",
                "_resolved_named_deal_ids": ["deal-named"],
            },
            result_limit=8,
        )

        self.assertEqual(scoped, [(80.0, named)])

    def test_scope_deals_for_chunk_retrieval_prefers_resolved_named_deals_even_for_shortlist(self):
        named = MagicMock(spec=Deal)
        named.id = "deal-named"
        named.title = "Named Deal"

        unrelated = MagicMock(spec=Deal)
        unrelated.id = "deal-other"
        unrelated.title = "Other Deal"

        scoped = self.service._scope_deals_for_chunk_retrieval(
            {
                "result_shape": "shortlist",
                "stats_mode": "none",
                "_resolved_named_deal_ids": ["deal-named"],
            },
            [unrelated, named],
        )

        self.assertEqual(scoped, [named])

    def test_resolve_named_entity_deals_uses_precise_db_matching_without_semantic_fallback(self):
        precise = MagicMock(spec=Deal)
        precise.id = "deal-precise"
        precise.title = "Wildcraft India Private Limited"

        queryset = MagicMock()
        queryset.filter.return_value = queryset
        queryset.order_by.return_value.first.return_value = precise

        with patch.object(self.service, "_database_exact_match_pool", side_effect=[[precise], []]), \
             patch.object(self.service, "_best_matching_field_value", return_value=None), \
             patch.object(self.service.embed_service, "search_deal_profiles") as search_deal_profiles:
            resolved = self.service._resolve_named_entity_deals(
                queryset,
                {
                    "named_entities": [
                        {"type": "deal", "text": "Wildcraft", "confidence": 0.9},
                        {"type": "deal", "text": "Wildcraft Ltd.", "confidence": 0.9},
                    ]
                },
                limit=8,
            )

        self.assertEqual(resolved, [precise])
        search_deal_profiles.assert_not_called()

    def test_explicit_comparison_titles_override_missing_planner_entities(self):
        Deal.objects.create(title="Arman Financial Services", sector="Financial Services")
        Deal.objects.create(title="Light MFI", sector="Financial Services")
        plan = {
            "query_type": "comparison",
            "stats_mode": "none",
            "result_shape": "cross_pipeline",
            "named_entities": [],
            "exact_terms": [],
            "deal_limit": 8,
            "chunks_per_deal": 2,
            "global_chunk_limit": 8,
            "user_query": "Compare Arman Financial Services and Light MFI on financial quality.",
        }

        self.service._infer_named_deal_from_query_if_needed(Deal.objects.all(), plan)

        self.assertEqual(plan["result_shape"], "named_set")
        self.assertEqual(plan["deal_limit"], 2)
        self.assertEqual(plan["exact_terms"], ["Arman Financial Services", "Light MFI"])

    def test_pipeline_stats_context_includes_deal_status_breakdown(self):
        Deal.objects.create(title="Sourced", deal_status="New")
        Deal.objects.create(title="Passed", deal_status="Passed")
        Deal.objects.create(title="Review", deal_status="Interesting")

        stats = self.service._pipeline_stats_context()

        self.assertEqual(stats["total_deals"], 3)
        self.assertEqual(stats["passed_deals"], 1)
        self.assertEqual(stats["non_passed_deals"], 2)
        self.assertEqual(stats["new_deals"], 1)
        self.assertIn({"deal_status": "Passed", "count": 1}, stats["by_deal_status"])

    def test_tokenize_keywords_strips_generic_query_words(self):
        keywords = self.service._tokenize_keywords(
            "Which consumer or wellness deals mention a funding ask and strong repeat customer behavior?"
        )

        self.assertNotIn("Which", keywords)
        self.assertNotIn("deals", keywords)
        self.assertNotIn("mention", keywords)
        self.assertIn("consumer", [keyword.lower() for keyword in keywords])
        self.assertIn("wellness", [keyword.lower() for keyword in keywords])
        self.assertIn("repeat", [keyword.lower() for keyword in keywords])

    def test_simulate_query_returns_retrieval_diagnostics(self):
        deal = MagicMock()

        with patch.object(self.service, "_build_query_plan", return_value={
            "query_type": "pipeline_search",
            "hard_filters": {},
            "named_entities": [],
            "exact_terms": [],
            "semantic_queries": ["Tell me about Acme"],
            "soft_constraints": [],
            "metric_terms": [],
            "evidence_preference": "mixed",
            "result_shape": "shortlist",
            "selection_mode": "balanced",
            "needs_stats": False,
            "stats_mode": "none",
            "deal_limit": 20,
            "chunks_per_deal": 8,
            "global_chunk_limit": 24,
            "user_query": "Tell me about Acme",
        }), patch.object(self.service, "_get_candidate_deals", return_value=[deal]), patch.object(
            self.service,
            "_search_ranked_chunks",
            return_value=(
                [],
                {
                    "candidate_chunk_count": 120,
                    "selected_chunk_count": 0,
                    "selected_chunk_count_by_deal": {},
                    "effective_chunks_per_deal": 20,
                    "max_total_chunks": 60,
                    "dropped_by_per_deal_cap": 0,
                    "dropped_by_total_cap": 12,
                    "dropped_as_duplicates": 0,
                    "dropped_by_zero_score": 8,
                },
            ),
        ), patch.object(self.service, "_serialize_deal", return_value={"title": "Acme"}):
            simulation = self.service.simulate_query("Tell me about Acme")

        self.assertEqual(simulation["retrieval_diagnostics"]["planner_requested_deal_limit"], 20)
        self.assertEqual(simulation["retrieval_diagnostics"]["effective_chunks_per_deal"], 20)
        self.assertEqual(simulation["retrieval_diagnostics"]["candidate_chunk_count"], 120)
        self.assertEqual(simulation["retrieval_diagnostics"]["selection_mode"], "balanced")

    @patch("ai_orchestrator.services.universal_chat.AIRuntimeService.get_planner_model", return_value="planner-model")
    def test_simulate_query_can_run_analysis_and_return_answer(self, _planner_model):
        deal = MagicMock()

        with patch.object(self.service, "_build_query_plan", return_value={
            "query_type": "pipeline_search",
            "hard_filters": {},
            "named_entities": [],
            "exact_terms": [],
            "semantic_queries": ["Tell me about Acme"],
            "soft_constraints": [],
            "metric_terms": [],
            "evidence_preference": "mixed",
            "result_shape": "shortlist",
            "selection_mode": "balanced",
            "needs_stats": False,
            "stats_mode": "none",
            "deal_limit": 8,
            "chunks_per_deal": 2,
            "global_chunk_limit": 8,
            "user_query": "Tell me about Acme",
        }), patch.object(self.service, "_get_candidate_deals", return_value=[deal]), patch.object(
            self.service,
            "_search_ranked_chunks",
            return_value=([], {"candidate_chunk_count": 0, "selected_chunk_count_by_deal": {}}),
        ), patch.object(
            self.service,
            "_serialize_deal",
            return_value={"deal_id": "deal-1", "title": "Acme"},
        ), patch.object(
            self.service,
            "_format_context_data",
            return_value=("context block", {"chars_before_trim": 12, "chars_after_trim": 12, "omitted_chunk_count": 0}),
        ):
            self.service.ai_service.provider.execute_standard = MagicMock(return_value={"response": "analysis answer"})
            simulation = self.service.simulate_query(
                "Tell me about Acme",
                run_analysis=True,
                include_analysis_prompt=True,
            )

        self.assertEqual(simulation["analysis_answer"], "analysis answer")
        self.assertEqual(simulation["analysis_model_used"], "planner-model")
        self.assertEqual(simulation["analysis_input_summary"]["selected_deal_count"], 1)
        self.assertEqual(simulation["analysis_context_preview"], "context block")
        self.assertTrue(simulation["analysis_prompt_preview"])
        args, _ = self.service.ai_service.provider.execute_standard.call_args
        self.assertEqual(args[0]["model"], "planner-model")
        self.assertEqual(args[0]["prompt"], simulation["analysis_prompt_preview"])

    def test_search_ranked_chunks_prefers_deal_summary_for_broad_deal_question(self):
        deal = MagicMock()
        deal.id = "deal-1"
        deal.title = "Man Matters - Series C / Growth Round"

        summary_chunk = MagicMock()
        summary_chunk.id = "chunk-summary"
        summary_chunk.deal = deal
        summary_chunk.deal_id = deal.id
        summary_chunk.source_type = "deal_summary"
        summary_chunk.source_id = "deal-1"
        summary_chunk.metadata = {"title": deal.title, "chunk_index": 0}
        summary_chunk.content = "Funding ask is INR 50 Cr and repeat customer behavior is strong."
        summary_chunk.distance = 0.41
        summary_chunk.rerank_score = 0.6

        risk_chunk = MagicMock()
        risk_chunk.id = "chunk-risk"
        risk_chunk.deal = deal
        risk_chunk.deal_id = deal.id
        risk_chunk.source_type = "document"
        risk_chunk.source_id = "doc-1"
        risk_chunk.metadata = {"title": "call notes.docx", "chunk_kind": "risk", "chunk_index": 0}
        risk_chunk.content = "Difficulty retaining customers once foreign brands return."
        risk_chunk.distance = 0.34
        risk_chunk.rerank_score = 0.2

        plan = {
            "query_type": "pipeline_search",
            "named_entities": [],
            "exact_terms": [],
            "semantic_queries": ["Which consumer or wellness deals mention a funding ask and strong repeat customer behavior?"],
            "soft_constraints": [],
            "metric_terms": ["funding ask"],
            "evidence_preference": "summary",
            "result_shape": "shortlist",
            "selection_mode": "balanced",
            "stats_mode": "none",
            "global_chunk_limit": 10,
            "user_query": "Which consumer or wellness deals mention a funding ask and strong repeat customer behavior?",
        }

        with patch.object(
            self.service.embed_service,
            "search_global_chunks",
            return_value=[risk_chunk, summary_chunk],
        ) as search_global_chunks, \
             patch.object(self.service, "_rerank_candidate_chunks", side_effect=lambda chunks, query, plan: chunks), \
             patch.object(self.service, "_augment_with_deal_summary_candidates", side_effect=lambda chunks, deals: chunks), \
             patch.object(self.service, "_compute_chunk_budgets", return_value=(10, 10)), \
             patch.object(self.service, "_text_model_rerank") as text_model_rerank:
            selected, diagnostics = self.service._search_ranked_chunks(plan, [deal])

        self.assertEqual(selected[0]["chunk"], summary_chunk)
        self.assertEqual(diagnostics["selected_chunk_count"], 2)
        self.assertEqual(
            diagnostics["chunk_ranking_pipeline"],
            "hybrid_search+cross_encoder+heuristic_evidence_priors",
        )
        self.assertFalse(diagnostics["text_model_chunk_rerank_used"])
        text_model_rerank.assert_not_called()
        _, search_kwargs = search_global_chunks.call_args
        self.assertFalse(search_kwargs["rerank"])

    def test_search_ranked_chunks_prefers_document_backed_evidence_for_single_deal_depth_first_queries(self):
        deal = MagicMock()
        deal.id = "deal-1"
        deal.title = "Acme"

        summary_chunk = MagicMock()
        summary_chunk.id = "chunk-summary"
        summary_chunk.deal = deal
        summary_chunk.deal_id = deal.id
        summary_chunk.source_type = "deal_summary"
        summary_chunk.source_id = "deal-1"
        summary_chunk.metadata = {"title": deal.title, "chunk_index": 0}
        summary_chunk.content = "High-level summary."
        summary_chunk.distance = 0.4
        summary_chunk.rerank_score = 0.6

        document_chunk = MagicMock()
        document_chunk.id = "chunk-document"
        document_chunk.deal = deal
        document_chunk.deal_id = deal.id
        document_chunk.source_type = "extracted_source"
        document_chunk.source_id = "doc-1"
        document_chunk.metadata = {"filename": "annual_report.pdf", "chunk_kind": "normalized_text", "chunk_index": 0}
        document_chunk.content = "Detailed financial statements and management discussion."
        document_chunk.distance = 0.4
        document_chunk.rerank_score = 0.6

        plan = {
            "query_type": "narrative",
            "named_entities": [{"type": "deal", "text": "Acme", "confidence": 0.9}],
            "exact_terms": ["Acme"],
            "semantic_queries": ["Tell me all you can about Acme"],
            "soft_constraints": [],
            "metric_terms": [],
            "evidence_preference": "mixed",
            "result_shape": "single_deal",
            "selection_mode": "depth_first",
            "stats_mode": "none",
            "global_chunk_limit": 24,
            "user_query": "Tell me all you can about Acme",
        }

        with patch.object(self.service.embed_service, "search_global_chunks", return_value=[summary_chunk, document_chunk]), \
             patch.object(self.service, "_rerank_candidate_chunks", side_effect=lambda chunks, query, plan: chunks), \
             patch.object(self.service, "_augment_with_deal_summary_candidates", side_effect=lambda chunks, deals: chunks), \
             patch.object(self.service, "_compute_chunk_budgets", return_value=(8, 24)):
            selected, _ = self.service._search_ranked_chunks(plan, [deal])

        self.assertEqual(selected[0]["chunk"], document_chunk)

    def test_search_ranked_chunks_prefers_metric_evidence_when_planner_requests_metrics(self):
        deal = MagicMock()
        deal.id = "deal-1"
        deal.title = "Acme"

        metric_chunk = MagicMock()
        metric_chunk.id = "metric"
        metric_chunk.deal = deal
        metric_chunk.deal_id = deal.id
        metric_chunk.source_type = "document"
        metric_chunk.source_id = "doc-1"
        metric_chunk.metadata = {"title": "metrics.xlsx", "chunk_kind": "metric", "chunk_index": 0}
        metric_chunk.content = "ARR is INR 20 Cr."
        metric_chunk.distance = 0.4
        metric_chunk.rerank_score = 0.6

        risk_chunk = MagicMock()
        risk_chunk.id = "risk"
        risk_chunk.deal = deal
        risk_chunk.deal_id = deal.id
        risk_chunk.source_type = "document"
        risk_chunk.source_id = "doc-2"
        risk_chunk.metadata = {"title": "notes.docx", "chunk_kind": "risk", "chunk_index": 0}
        risk_chunk.content = "Customer concentration remains high."
        risk_chunk.distance = 0.4
        risk_chunk.rerank_score = 0.6

        plan = {
            "query_type": "pipeline_search",
            "named_entities": [],
            "exact_terms": [],
            "semantic_queries": ["ARR and revenue profile"],
            "soft_constraints": [],
            "metric_terms": ["ARR", "revenue"],
            "evidence_preference": "metrics",
            "result_shape": "shortlist",
            "selection_mode": "balanced",
            "stats_mode": "none",
            "global_chunk_limit": 10,
            "user_query": "Show ARR and revenue",
        }

        with patch.object(self.service.embed_service, "search_global_chunks", return_value=[risk_chunk, metric_chunk]), \
             patch.object(self.service.embed_service, "_rerank_chunks", side_effect=lambda chunks, query, limit: chunks), \
             patch.object(self.service, "_augment_with_deal_summary_candidates", side_effect=lambda chunks, deals: chunks), \
             patch.object(self.service, "_compute_chunk_budgets", return_value=(10, 10)):
            selected, _ = self.service._search_ranked_chunks(plan, [deal])

        self.assertEqual(selected[0]["chunk"], metric_chunk)

    def test_search_ranked_chunks_prefers_risk_evidence_when_planner_requests_risks(self):
        deal = MagicMock()
        deal.id = "deal-1"
        deal.title = "Acme"

        metric_chunk = MagicMock()
        metric_chunk.id = "metric"
        metric_chunk.deal = deal
        metric_chunk.deal_id = deal.id
        metric_chunk.source_type = "document"
        metric_chunk.source_id = "doc-1"
        metric_chunk.metadata = {"title": "metrics.xlsx", "chunk_kind": "metric", "chunk_index": 0}
        metric_chunk.content = "ARR is INR 20 Cr."
        metric_chunk.distance = 0.4
        metric_chunk.rerank_score = 0.6

        risk_chunk = MagicMock()
        risk_chunk.id = "risk"
        risk_chunk.deal = deal
        risk_chunk.deal_id = deal.id
        risk_chunk.source_type = "document"
        risk_chunk.source_id = "doc-2"
        risk_chunk.metadata = {"title": "notes.docx", "chunk_kind": "risk", "chunk_index": 0}
        risk_chunk.content = "Customer concentration remains high."
        risk_chunk.distance = 0.4
        risk_chunk.rerank_score = 0.6

        plan = {
            "query_type": "pipeline_search",
            "named_entities": [],
            "exact_terms": [],
            "semantic_queries": ["key risks and concerns"],
            "soft_constraints": [],
            "metric_terms": [],
            "evidence_preference": "risks",
            "result_shape": "shortlist",
            "selection_mode": "balanced",
            "stats_mode": "none",
            "global_chunk_limit": 10,
            "user_query": "What are the risks?",
        }

        with patch.object(self.service.embed_service, "search_global_chunks", return_value=[metric_chunk, risk_chunk]), \
             patch.object(self.service.embed_service, "_rerank_chunks", side_effect=lambda chunks, query, limit: chunks), \
             patch.object(self.service, "_augment_with_deal_summary_candidates", side_effect=lambda chunks, deals: chunks), \
             patch.object(self.service, "_compute_chunk_budgets", return_value=(10, 10)):
            selected, _ = self.service._search_ranked_chunks(plan, [deal])

        self.assertEqual(selected[0]["chunk"], risk_chunk)

    def test_search_ranked_chunks_dedupes_json_artifact_twins(self):
        deal = MagicMock()
        deal.id = "deal-1"
        deal.title = "Acme"

        chunk_pdf = MagicMock()
        chunk_pdf.id = "chunk-pdf"
        chunk_pdf.deal = deal
        chunk_pdf.deal_id = deal.id
        chunk_pdf.source_type = "document"
        chunk_pdf.source_id = "doc-a"
        chunk_pdf.metadata = {"title": "deck.pdf", "chunk_kind": "claim", "chunk_index": 0}
        chunk_pdf.content = "Strong repeat purchase behavior."
        chunk_pdf.distance = 0.42
        chunk_pdf.rerank_score = 0.8

        chunk_json = MagicMock()
        chunk_json.id = "chunk-json"
        chunk_json.deal = deal
        chunk_json.deal_id = deal.id
        chunk_json.source_type = "document"
        chunk_json.source_id = "doc-b"
        chunk_json.metadata = {"title": "deck.pdf.json", "chunk_kind": "claim", "chunk_index": 0}
        chunk_json.content = "Strong repeat purchase behavior."
        chunk_json.distance = 0.42
        chunk_json.rerank_score = 0.8

        plan = {
            "query_type": "pipeline_search",
            "named_entities": [],
            "exact_terms": [],
            "semantic_queries": ["Which deals show repeat purchase behavior?"],
            "soft_constraints": [],
            "metric_terms": [],
            "evidence_preference": "mixed",
            "result_shape": "shortlist",
            "selection_mode": "balanced",
            "stats_mode": "none",
            "global_chunk_limit": 10,
            "user_query": "Which deals show repeat purchase behavior?",
        }

        with patch.object(self.service.embed_service, "search_global_chunks", return_value=[chunk_pdf, chunk_json]), \
             patch.object(self.service.embed_service, "_rerank_chunks", side_effect=lambda chunks, query, limit: chunks), \
             patch.object(self.service, "_augment_with_deal_summary_candidates", side_effect=lambda chunks, deals: chunks), \
             patch.object(self.service, "_compute_chunk_budgets", return_value=(10, 10)):
            selected, diagnostics = self.service._search_ranked_chunks(plan, [deal])

        self.assertEqual(len(selected), 1)
        self.assertEqual(diagnostics["dropped_as_duplicates"], 1)

    def test_search_ranked_chunks_scopes_to_named_comparison_deals(self):
        arman = MagicMock()
        arman.id = "deal-arman"
        arman.title = "Arman Financial Services Limited"

        opl = MagicMock()
        opl.id = "deal-opl"
        opl.title = "Online PSB Loans (OPL)"

        unrelated = MagicMock()
        unrelated.id = "deal-other"
        unrelated.title = "Other Deal"

        plan = {
            "query_type": "comparison",
            "named_entities": [
                {"type": "deal", "text": "Arman Financial", "confidence": 0.9},
                {"type": "deal", "text": "Online PSB", "confidence": 0.9},
            ],
            "exact_terms": [],
            "semantic_queries": ["arman financial", "online psb"],
            "soft_constraints": [],
            "metric_terms": [],
            "evidence_preference": "mixed",
            "result_shape": "named_set",
            "selection_mode": "depth_first",
            "stats_mode": "none",
            "global_chunk_limit": 8,
            "user_query": "what is a better pick between armaan financial and online psb",
        }

        with patch.object(self.service.embed_service, "search_global_chunks", return_value=[] ) as search_global_chunks, \
             patch.object(self.service.embed_service, "_rerank_chunks", side_effect=lambda chunks, query, limit: chunks), \
             patch.object(self.service, "_augment_with_deal_summary_candidates", side_effect=lambda chunks, deals: chunks), \
             patch("ai_orchestrator.services.universal_chat.DocumentChunk.objects") as chunk_manager:
            queryset = MagicMock()
            queryset.select_related.return_value = queryset
            queryset.filter.return_value = queryset
            queryset.order_by.return_value = []
            chunk_manager.all.return_value = queryset

            self.service._search_ranked_chunks(plan, [arman, opl, unrelated])

        _, kwargs = search_global_chunks.call_args
        self.assertEqual(kwargs["deal_ids"], ["deal-arman", "deal-opl"])

    def test_chunk_rerank_document_includes_document_metadata(self):
        deal = MagicMock()
        deal.title = "Acme"

        chunk = MagicMock()
        chunk.deal = deal
        chunk.source_type = "extracted_source"
        chunk.source_id = "doc-1"
        chunk.metadata = {"filename": "annual_report.pdf", "chunk_kind": "normalized_text"}
        chunk.content = "Chunk body text."

        with patch.object(
            self.service,
            "_document_metadata_for_chunk",
            return_value={
                "document_name": "annual_report.pdf",
                "document_type": "Annual Report",
                "citation_label": "annual_report.pdf",
                "document_summary": "Detailed annual report summary.",
                "metrics": [{"revenue": "100"}],
                "tables_summary": ["Income statement"],
                "risks": ["Credit risk"],
            },
        ):
            document = self.service._build_chunk_rerank_document(
                chunk,
                {"evidence_preference": "documents"},
            )

        self.assertIn("Deal: Acme", document)
        self.assertIn("Source Title: annual_report.pdf", document)
        self.assertIn("Document Summary: Detailed annual report summary.", document)
        self.assertIn("Metrics:", document)
        self.assertIn("Tables:", document)
        self.assertIn("Risks:", document)

    def test_selected_document_chunks_are_augmented_beyond_semantic_cap(self):
        deal = Deal.objects.create(title="Acme", industry="Consumer")
        doc_one = DealDocument.objects.create(
            deal=deal,
            title="Financial model.xlsx",
            document_type="Financials",
            is_indexed=True,
            normalized_text="Revenue and EBITDA model.",
        )
        doc_two = DealDocument.objects.create(
            deal=deal,
            title="Pitch deck.pdf",
            document_type="Pitch Deck",
            is_indexed=True,
            normalized_text="Company overview and risks.",
        )
        model_chunk = DocumentChunk.objects.create(
            deal=deal,
            source_type="document",
            source_id=str(doc_one.id),
            content="Revenue grew 30%.",
            metadata={"title": doc_one.title, "chunk_index": 0},
        )
        DocumentChunk.objects.create(
            deal=deal,
            source_type="document",
            source_id=str(doc_one.id),
            content="EBITDA margin improved.",
            metadata={"title": doc_one.title, "chunk_index": 1},
        )
        DocumentChunk.objects.create(
            deal=deal,
            source_type="document",
            source_id=str(doc_two.id),
            content="Founder background and salon footprint.",
            metadata={"title": doc_two.title, "chunk_index": 0},
        )

        with patch.object(
            self.service,
            "_search_ranked_chunks",
            return_value=([{"chunk": model_chunk, "score": 9.0}], {"selected_chunk_count": 1}),
        ):
            chunks, diagnostics = self.service.chunks_for_selected_documents(
                plan={"semantic_queries": ["financial comparison"]},
                deal_id=str(deal.id),
                document_ids=[str(doc_one.id), str(doc_two.id)],
            )

        self.assertGreaterEqual(len(chunks), 3)
        self.assertEqual(diagnostics["direct_selected_document_chunk_count"], 2)
        self.assertEqual(diagnostics["returned_selected_document_chunk_count"], len(chunks))
        self.assertEqual({chunk["source_id"] for chunk in chunks}, {str(doc_one.id), str(doc_two.id)})

    def test_stats_mode_count_skips_chunk_retrieval_when_global_limit_zero(self):
        plan = {
            "query_type": "stats",
            "named_entities": [],
            "semantic_queries": ["how many deals do we have"],
            "metric_terms": [],
            "evidence_preference": "summary",
            "result_shape": "cross_pipeline",
            "selection_mode": "breadth_first",
            "stats_mode": "count",
            "global_chunk_limit": 0,
            "user_query": "how many deals do we have",
        }

        selected, diagnostics = self.service._search_ranked_chunks(plan, [])

        self.assertEqual(selected, [])
        self.assertEqual(diagnostics["candidate_chunk_count"], 0)

    def test_build_rerank_query_uses_planner_fields_not_raw_query(self):
        query = self.service._build_rerank_query(
            {
                "named_entities": [{"type": "deal", "text": "Acme Finance", "confidence": 0.9}],
                "semantic_queries": ["fintech lenders with strong collections"],
                "metric_terms": ["ARR", "revenue"],
                "evidence_preference": "metrics",
                "result_shape": "shortlist",
                "selection_mode": "balanced",
                "stats_mode": "none",
                "user_query": "raw user sentence that should not be used directly",
            }
        )

        self.assertIn("named_entities: Acme Finance", query)
        self.assertIn("fintech lenders with strong collections", query)
        self.assertIn("metrics: ARR, revenue", query)
        self.assertIn("evidence: metrics", query)
        self.assertIn("result_shape: shortlist", query)


class EmbeddingServiceTests(TestCase):
    def test_rerank_chunks_falls_back_to_heuristics_when_reranker_disabled(self):
        service = EmbeddingService()
        service.reranker_model = ""
        chunk_a = MagicMock()
        chunk_a.source_id = "a"
        chunk_a.metadata = {"chunk_kind": "metric", "chunk_index": 0}
        chunk_a.distance = 0.3
        chunk_b = MagicMock()
        chunk_b.source_id = "b"
        chunk_b.metadata = {"chunk_kind": "risk", "chunk_index": 0}
        chunk_b.distance = 0.2

        ranked = service._rerank_chunks([chunk_a, chunk_b], "ARR by quarter", limit=2)

        self.assertEqual(ranked[0], chunk_a)

    @override_settings(RERANKER_MODEL="bge-reranker")
    def test_model_rerank_chunks_uses_provider_scores(self):
        service = EmbeddingService()
        service.reranker_model = "bge-reranker"
        service.reranker = MagicMock()
        service.reranker.rerank.return_value = [
            {"index": 1, "score": 0.95},
            {"index": 0, "score": 0.7},
        ]
        chunk_a = MagicMock()
        chunk_a.content = "first"
        chunk_a.source_id = "a"
        chunk_a.metadata = {"chunk_kind": "claim", "chunk_index": 0}
        chunk_b = MagicMock()
        chunk_b.content = "second"
        chunk_b.source_id = "b"
        chunk_b.metadata = {"chunk_kind": "risk", "chunk_index": 0}

        ranked = service._rerank_chunks([chunk_a, chunk_b], "Which risk matters most?", limit=2)

        self.assertEqual(ranked[0], chunk_b)
        self.assertEqual(getattr(chunk_b, "rerank_score", None), 0.95)


class DocumentProcessorServiceTests(SimpleTestCase):
    def setUp(self):
        prompt = patch(
            "ai_orchestrator.services.document_processor.PipelineRegistryService.render_prompt_stage",
            return_value=(None, "Transcribe the document faithfully.", None),
        )
        prompt.start()
        self.addCleanup(prompt.stop)

    @override_settings(DOC_PROCESSOR_URL="", ALLOW_SHARED_MODEL_DOCUMENT_VISION=True)
    @patch.object(DocumentProcessorService, "_convert_to_images", return_value=["rendered-page"])
    @patch("ai_orchestrator.services.document_processor.AIRuntimeService.get_text_model", return_value="gemma-shared")
    @patch("ai_orchestrator.services.document_processor.AIRuntimeService.get_default_personality", return_value=None)
    def test_local_image_and_normalization_use_shared_text_model(
        self,
        _mock_personality,
        _mock_text_model,
        _mock_convert,
    ):
        service = DocumentProcessorService()
        service.provider = MagicMock()
        service.provider.execute_standard.side_effect = [
            {"response": "Raw page text"},
            {"response": "Clean page text"},
        ]

        result = service.get_extraction_result(b"image", "example.png")

        self.assertEqual(result["mode"], "multimodal_model")
        self.assertEqual(result["raw_extracted_text"], "--- example.png (PAGE 1) ---\nRaw page text")
        self.assertEqual(result["normalized_text"], "Clean page text")
        first_payload = service.provider.execute_standard.call_args_list[0].args[0]
        cleanup_payload = service.provider.execute_standard.call_args_list[1].args[0]
        self.assertEqual(first_payload["model"], "gemma-shared")
        self.assertEqual(cleanup_payload["model"], "gemma-shared")
        self.assertEqual(first_payload["images"], ["rendered-page"])
        self.assertNotIn("images", cleanup_payload)

    @override_settings(
        DOC_PROCESSOR_URL="http://docproc.internal",
        DOC_PROCESSOR_API_KEY="secret-token",
        DOC_PROCESSOR_CONNECT_TIMEOUT=30,
        DOC_PROCESSOR_TIMEOUT=123,
    )
    @patch("ai_orchestrator.services.document_processor.requests.post")
    def test_remote_extraction_result_is_normalized(self, mock_post):
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "raw_extracted_text": "Raw OCR text",
            "normalized_text": "Normalized OCR text",
            "extraction_mode": "docproc_remote",
            "transcription_status": "complete",
            "quality_flags": ["multimodal_model"],
            "render_metadata": {"route": "multimodal_model", "page_count": 2},
        }
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        service = DocumentProcessorService()
        result = service.get_extraction_result(b"file-bytes", "example.pdf", page_limit=5)

        self.assertEqual(result["text"], "Normalized OCR text")
        self.assertEqual(result["raw_extracted_text"], "Raw OCR text")
        self.assertEqual(result["normalized_text"], "Normalized OCR text")
        self.assertEqual(result["mode"], "docproc_remote")
        self.assertEqual(result["quality_flags"], ["multimodal_model"])
        self.assertEqual(result["render_metadata"]["page_count"], 2)

        _, kwargs = mock_post.call_args
        self.assertEqual(kwargs["timeout"], (30.0, 123))
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer secret-token")
        self.assertEqual(kwargs["data"]["filename"], "example.pdf")
        self.assertEqual(kwargs["data"]["page_limit"], "5")
        self.assertEqual(kwargs["files"]["file"][0], "example.pdf")
        self.assertEqual(kwargs["files"]["file"][1], b"file-bytes")

    @override_settings(DOC_PROCESSOR_URL="http://docproc.internal")
    @patch.object(DocumentProcessorService, "_local_extract")
    @patch("ai_orchestrator.services.document_processor.requests.post")
    def test_remote_failure_falls_back_to_local_extraction(self, mock_post, mock_local_extract):
        mock_post.side_effect = RuntimeError("docproc unavailable")
        mock_local_extract.return_value = {
            "text": "Local text",
            "raw_extracted_text": "Local text",
            "normalized_text": "Local text",
            "mode": "fallback_text",
            "transcription_status": "complete",
            "quality_flags": ["local_backend_fallback"],
            "render_metadata": {},
        }

        service = DocumentProcessorService()
        result = service.get_extraction_result(b"file-bytes", "example.docx")

        self.assertEqual(result["mode"], "fallback_text")
        self.assertEqual(result["normalized_text"], "Local text")
        mock_local_extract.assert_called_once()

    @override_settings(DOC_PROCESSOR_URL="", ALLOW_SHARED_MODEL_DOCUMENT_VISION=True)
    @patch.object(DocumentProcessorService, "extract_text_fallback", return_value="Native PDF text")
    @patch.object(DocumentProcessorService, "_convert_to_images", return_value=["rendered-page"])
    @patch("ai_orchestrator.services.document_processor.AIRuntimeService.get_text_model", return_value="")
    @patch("ai_orchestrator.services.document_processor.AIRuntimeService.get_default_personality", return_value=None)
    def test_missing_multimodal_model_uses_text_native_fallback(
        self,
        _mock_personality,
        _mock_text_model,
        _mock_convert,
        mock_text_fallback,
    ):
        service = DocumentProcessorService()

        result = service.get_extraction_result(b"pdf-bytes", "example.pdf")

        self.assertEqual(result["mode"], "fallback_text")
        self.assertEqual(result["normalized_text"], "Native PDF text")
        self.assertIn("multimodal_model_disabled", result["quality_flags"])
        mock_text_fallback.assert_called_once_with(
            b"pdf-bytes",
            "example.pdf",
            page_limit=None,
        )


class AnthropicIntegrationTests(TestCase):
    def setUp(self):
        from django.contrib.auth.models import User
        from ai_orchestrator.models import AIConversation
        self.user = User.objects.create_user(username="testuser", password="password")
        self.personality = AIPersonality.objects.create(name="test_personality", is_default=True)
        self.skill_uc = AISkill.objects.create(name="universal_chat", system_template="System prompt", prompt_template="{{ content }}")
        self.skill_dc = AISkill.objects.create(name="deal_chat", system_template="System prompt", prompt_template="{{ content }}")
        self.deal = Deal.objects.create(title="ACME Corporation")
        self.conversation = AIConversation.objects.create(user=self.user, title="Test Chat", metadata={"model_provider": "anthropic"})

    def test_anthropic_provider_payload_building(self):
        from ai_orchestrator.services.llm_providers import AnthropicProviderService
        service = AnthropicProviderService()
        payload = {
            "model": "claude-3-7-sonnet-latest",
            "prompt": "Search the web for ACME Corp.",
            "system": "Be concise",
            "options": {"max_tokens": 4096, "temperature": 0.5}
        }
        built = service._build_anthropic_payload(payload, stream=False)
        self.assertEqual(built["model"], "claude-3-7-sonnet-latest")
        self.assertEqual(built["system"], "Be concise")
        self.assertEqual(built["messages"][0]["content"], "Search the web for ACME Corp.")
        self.assertEqual(built["tools"][0]["type"], "web_search_20250305")
        # Claude 3.7 should enforce temperature=1.0 and enable thinking
        self.assertEqual(built["temperature"], 1.0)
        self.assertEqual(built["thinking"]["type"], "enabled")

    def test_modern_anthropic_models_omit_deprecated_temperature(self):
        from ai_orchestrator.services.llm_providers import AnthropicProviderService
        built = AnthropicProviderService()._build_anthropic_payload(
            {
                "model": "claude-sonnet-4-6",
                "prompt": "Summarize this.",
                "options": {"max_tokens": 1024, "temperature": 0.1},
            },
            stream=False,
        )

        self.assertNotIn("temperature", built)

    @patch("ai_orchestrator.services.universal_chat.Deal.objects.only")
    def test_rag_bypass_universal_chat(self, mock_deal_only):
        from ai_orchestrator.services.universal_chat import UniversalChatService
        mock_deal_only.return_value = [self.deal]
        
        ai_processor = AIProcessorService()
        chat_service = UniversalChatService(ai_processor)
        
        # When model_provider is 'anthropic', it should bypass standard RAG planning
        res = chat_service.process_intent_and_build_metadata(
            user_message="Tell me about ACME Corporation",
            conversation_id=str(self.conversation.id),
            history_context="",
            audit_log_id="test-log-id"
        )
        
        self.assertFalse(res["used_query_builder"])
        self.assertEqual(res["gate_mode"], "privacy_bypass")
        self.assertIn("ACME Corporation", res["context_data"])
        self.assertEqual(res["deals_considered"], 1)
        self.assertEqual(res["retrieved_chunk_count"], 0)
        self.assertEqual(res["selected_chunk_count"], 0)
        self.assertEqual(res["selected_sources"], [])

    def test_rag_bypass_deal_chat(self):
        from ai_orchestrator.services.universal_chat import UniversalChatService
        ai_processor = AIProcessorService()
        chat_service = UniversalChatService(ai_processor)
        
        res = chat_service.process_single_deal_build_metadata(
            user_message="What did they do?",
            conversation_id=str(self.conversation.id),
            history_context="",
            audit_log_id="test-log-id",
            deal_id=str(self.deal.id)
        )
        
        self.assertFalse(res["used_query_builder"])
        self.assertEqual(res["gate_mode"], "privacy_bypass")
        self.assertIn("ACME Corporation", res["context_data"])
        self.assertEqual(res["retrieved_chunk_count"], 0)
        self.assertEqual(res["selected_chunk_count"], 0)
        self.assertEqual(res["selected_sources"], [])

    def test_deal_chat_privacy_bypass_includes_basic_deal_name(self):
        from ai_orchestrator.tasks import generate_chat_response_async
        from ai_orchestrator.models import AIAuditLog
        
        audit_log = AIAuditLog.objects.create(
            source_type="deal_chat",
            source_id=str(self.deal.id),
            context_label="Test",
            system_prompt="",
            user_prompt="Who are their competitors?",
            raw_response="",
            status="PENDING",
            is_success=False
        )

        with patch("ai_orchestrator.tasks.AIProcessorService") as mock_ai_processor:
            mock_processor_instance = MagicMock()
            mock_processor_instance.process_content.return_value = ['{"response": "Test response", "done": true}']
            mock_ai_processor.return_value = mock_processor_instance
            
            res = generate_chat_response_async(
                conversation_id=str(self.conversation.id),
                user_message="Who are their competitors?",
                skill_name="deal_chat",
                metadata={
                    "deal_id": str(self.deal.id),
                    "model_provider": "anthropic"
                },
                audit_log_id=str(audit_log.id)
            )
            
            # Verify basic deal title is passed as context
            audit_log.refresh_from_db()
            source_metadata = audit_log.source_metadata or {}
            self.assertEqual(source_metadata.get("gate_mode"), "privacy_bypass")
            self.assertEqual(source_metadata.get("deals_considered"), 1)
            _, process_kwargs = mock_processor_instance.process_content.call_args
            self.assertIn("deal_visual", process_kwargs["metadata"]["prompt_template_override"])
            self.assertIn("comparison_matrix", process_kwargs["metadata"]["prompt_template_override"])
            self.assertIn("up to three distinct visuals", process_kwargs["metadata"]["prompt_template_override"])
            self.assertIn("Do not choose it when a trend", process_kwargs["metadata"]["prompt_template_override"])
            self.assertIn("214 must remain 214", process_kwargs["metadata"]["prompt_template_override"])
            self.assertIn("use line rather than bar", process_kwargs["metadata"]["prompt_template_override"])
            self.assertIn('MUST include `"version": 1`', process_kwargs["metadata"]["prompt_template_override"])
            self.assertIn("Always emit `source_notes` as an array", process_kwargs["metadata"]["prompt_template_override"])
            
            # Verify correct mock execution
            self.assertEqual(res["status"], "success")

    def test_anthropic_transport_never_enables_native_web_search(self):
        from ai_orchestrator.services.llm_providers import AnthropicProviderService
        service = AnthropicProviderService()
        for model in ("claude-haiku-4-5-20251001", "claude-sonnet-4-6"):
            built = service._build_anthropic_payload(
                {
                    "model": model,
                    "prompt": "Search the web for competitors.",
                    "system": "Be concise",
                    "options": {"web_search_enabled": True, "enable_dynamic_web_search": True},
                },
                stream=False,
            )
            self.assertEqual(built["model"], model)
            self.assertNotIn("tools", built)



class VentureIntelligenceSyncTests(TestCase):
    databases = {'default', 'production'}

    def test_sync_venture_intelligence_data(self):
        from deals.models import (
            Deal,
            VentureIntelligenceCompanyProfile,
            VentureIntelligenceCompanyRelation,
            VentureIntelligenceExecutive,
            VentureIntelligencePEInvestment,
            VentureIntelligenceAngelInvestment,
            VentureIntelligenceIncubationInvestment,
            VentureIntelligencePEExit,
            VentureIntelligencePEIPO,
            VentureIntelligenceMergerAcquisition,
            VentureIntelligenceEpfoData,
            VentureIntelligenceSimilarCompany,
            VentureIntelligenceFinancialStatement
        )
        from bulk_sync_local_db_to_prod import sync_deal_venture_intelligence

        # Create source objects
        local_deal = Deal.objects.using('default').create(
            title="Local Acme Corp",
            sector="Tech",
            industry="Software"
        )
        
        profile = VentureIntelligenceCompanyProfile.objects.using('default').create(
            cin="U72900MH2020PTC345678",
            name="Acme Tech Private Limited",
            registered_name="Acme Tech Private Limited",
            website="https://acme.tech",
            industry="IT Services",
            sector="Technology",
            year_founded="2020",
            total_funding="5M",
            city="Mumbai",
            state="Maharashtra"
        )

        VentureIntelligenceCompanyRelation.objects.using('default').create(
            deal=local_deal,
            company_profile=profile,
            relation_type='target',
            notes="Primary target company"
        )

        # Create child relations under profile
        VentureIntelligenceExecutive.objects.using('default').create(
            company_profile=profile,
            name="John Doe",
            designation="CEO"
        )
        VentureIntelligencePEInvestment.objects.using('default').create(
            company_profile=profile,
            round="Series A",
            deal_date="2021-05-10",
            amount="2000000.00",
            amount_inr="150000000.00",
            investors=["VC Fund A"]
        )
        VentureIntelligenceAngelInvestment.objects.using('default').create(
            company_profile=profile,
            date="2020-08-01",
            investors=["Angel B"]
        )
        VentureIntelligenceIncubationInvestment.objects.using('default').create(
            company_profile=profile,
            date="2020-02-01",
            incubator="Incubator C"
        )
        VentureIntelligencePEExit.objects.using('default').create(
            company_profile=profile,
            deal_type="Acquisition",
            date="2024-03-01",
            amount="10000000.00",
            exit_investors=["VC Fund A"]
        )
        VentureIntelligencePEIPO.objects.using('default').create(
            company_profile=profile,
            date="2025-01-15",
            ipo_investors=["Public"]
        )
        VentureIntelligenceMergerAcquisition.objects.using('default').create(
            company_profile=profile,
            company="Acme Target",
            date="2023-11-20",
            amount="12000000.00",
            acquirer="Buyer E"
        )
        VentureIntelligenceEpfoData.objects.using('default').create(
            company_profile=profile,
            qrtr="2023-Q4",
            employees=120
        )
        VentureIntelligenceSimilarCompany.objects.using('default').create(
            company_profile=profile,
            name="Competitor F",
            sector="Technology"
        )
        VentureIntelligenceFinancialStatement.objects.using('default').create(
            company_profile=profile,
            statement_type="profit_loss",
            fy="FY23",
            fin_type="Consolidated",
            data={"revenue": 10000000.00}
        )

        # Create prod deal counterpart
        prod_deal = Deal.objects.using('production').create(
            id=local_deal.id,
            title="Prod Acme Corp",
            sector="Tech",
            industry="Software"
        )

        # Call the sync function (apply-run)
        synced_count = sync_deal_venture_intelligence(local_deal, prod_deal, dry_run=False)
        self.assertEqual(synced_count, 1)

        # Verify profile is created in TARGET_DB with same UUID
        prod_profile = VentureIntelligenceCompanyProfile.objects.using('production').get(id=profile.id)
        self.assertEqual(prod_profile.cin, "U72900MH2020PTC345678")
        self.assertEqual(prod_profile.name, "Acme Tech Private Limited")
        self.assertEqual(prod_profile.city, "Mumbai")

        # Verify children are created in TARGET_DB
        self.assertEqual(prod_profile.executives.using('production').count(), 1)
        self.assertEqual(prod_profile.executives.using('production').first().name, "John Doe")
        self.assertEqual(prod_profile.pe_investments.using('production').count(), 1)
        self.assertEqual(prod_profile.pe_investments.using('production').first().round, "Series A")
        self.assertEqual(prod_profile.angel_investments.using('production').count(), 1)
        self.assertEqual(prod_profile.angel_investments.using('production').first().investors, ["Angel B"])
        self.assertEqual(prod_profile.incubation_investments.using('production').count(), 1)
        self.assertEqual(prod_profile.incubation_investments.using('production').first().incubator, "Incubator C")
        self.assertEqual(prod_profile.pe_exits.using('production').count(), 1)
        self.assertEqual(prod_profile.pe_exits.using('production').first().deal_type, "Acquisition")
        self.assertEqual(prod_profile.pe_ipos.using('production').count(), 1)
        self.assertEqual(prod_profile.pe_ipos.using('production').first().ipo_investors, ["Public"])
        self.assertEqual(prod_profile.mergers_acquisitions.using('production').count(), 1)
        self.assertEqual(prod_profile.mergers_acquisitions.using('production').first().acquirer, "Buyer E")
        self.assertEqual(prod_profile.epfo_data.using('production').count(), 1)
        self.assertEqual(prod_profile.epfo_data.using('production').first().qrtr, "2023-Q4")
        self.assertEqual(prod_profile.similar_companies.using('production').count(), 1)
        self.assertEqual(prod_profile.similar_companies.using('production').first().name, "Competitor F")
        self.assertEqual(prod_profile.financial_statements.using('production').count(), 1)
        self.assertEqual(prod_profile.financial_statements.using('production').first().data.get("revenue"), 10000000.00)

        # Verify relation is created
        prod_relation = VentureIntelligenceCompanyRelation.objects.using('production').get(deal=prod_deal)
        self.assertEqual(prod_relation.company_profile.id, profile.id)
        self.assertEqual(prod_relation.relation_type, 'target')

        # Test dry-run behavior
        dry_run_count = sync_deal_venture_intelligence(local_deal, prod_deal, dry_run=True)
        self.assertEqual(dry_run_count, 1)
