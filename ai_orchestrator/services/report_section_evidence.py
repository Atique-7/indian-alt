from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from decimal import Decimal, InvalidOperation
from types import SimpleNamespace
from urllib.parse import urlsplit

from django.conf import settings
from django.core.exceptions import ObjectDoesNotExist

from ai_orchestrator.models import DocumentChunk
from ai_orchestrator.services.bulk_prompt_contracts import BULK3_SECTION_INSTRUCTIONS
from ai_orchestrator.services.embedding_processor import EmbeddingService
from ai_orchestrator.services.pipeline_registry import PipelineRegistryService
from ai_orchestrator.services.token_budget import estimate_message_tokens as estimate_tokens


SECTION_RETRIEVAL_TERMS = {
    "Executive Summary": "investment verdict company business model products geography raise use of funds revenue EBITDA cash burn valuation management market share funding history competitive position key risks accounting quality diligence gates",
    "Company Details": "company incorporation legal entities subsidiaries products customers sales contracts pricing discounts channels backlog returns complaints suppliers factories machinery capacity utilization production lead times scrap downtime inventory workforce intellectual property patents trademarks",
    "Promoter and Management Details": "founder promoter directors senior management roles tenure ownership ESOP compensation past ventures board independence attrition succession management references internal controls delegation audit qualifications related party transactions budget variance reporting",
    "Industry Overview": "industry demand market size TAM SAM SOM market share growth competitors substitutes price quality service innovation seasonality cyclicality imports exports supply capacity regulation entry barriers distribution customer bargaining supplier bargaining",
    "Transaction Details": "fund raise rationale prior rounds failed processes investment amount term sheet CCPS OCPS ESOP warrants convertibles cap table share classes pre-money post-money dilution use of funds debt covenants guarantees collateral investor rights",
    "Key Financials": "historical projected P&L audited statements revenue sales margins gross margin contribution margin EBITDA PAT operating cash flow free cash flow balance sheet working capital receivables aging payables inventory cash debt ROCE ROIC ROE DuPont provisions exceptional items capex forecasts budget variance tax",
    "Transaction / Trading Multiples": "transaction comparable trading comparable valuation revenue multiple EBITDA multiple market cap CAGR margins debt cash acquirer investor deal date India global peers DCF WACC terminal growth premium discount",
    "Risk Factors": "risk downside concentration customer supplier distributor promoter key person product obsolescence IP capacity downtime labor safety cash conversion earnings quality debt covenant tax litigation regulatory environmental insurance mitigant diligence",
    "Investment Rationale": "investment thesis rationale customer retention market share product reputation moat IP unit economics operating efficiency management execution cash conversion capital efficiency valuation counterevidence durability diligence condition",
    "Exit Considerations": "exit valuation entry valuation multiple dilution stake proceeds return IRR MOIC buyer IPO strategic acquisition secondary sale preference stack future capital DCF WACC exit timing sensitivity",
    "Next Steps": "diligence gap open question customer supplier management references plant inspection audited accounts cash flow reconciliation receivables aging cap table debt covenant tax litigation environmental permit insurance valuation comparable DCF action owner priority",
}


# The semantic query must retrieve material that can challenge a thesis, not
# merely passages that describe the company. Keep the original section terms
# for continuity with indexed deal documents and add evidence of the tests.
SECTION_RETRIEVAL_TESTS = {
    "Executive Summary": "investment committee recommendation decision conditions contrary evidence failed fundraise delayed spending forecast miss liquidity shortfall source conflict",
    "Company Details": "customer cohort retention lost accounts order cancellations product returns warranty claims gross margin by product factory utilization downtime scrap supplier alternatives inventory aging operating bottleneck",
    "Promoter and Management Details": "management track record budget versus actual missed milestones leadership departures founder dependence related party transactions auditor findings board minutes succession references incentive terms",
    "Industry Overview": "market size methodology comparable period geography company market share versus industry growth pricing pressure lost bids competitor wins imports substitutes excess capacity customer switching",
    "Transaction Details": "signed term sheet shareholder agreement fully diluted cap table conversion waterfall liquidation preference debt maturity cash runway sources and uses prior failed raise consent rights",
    "Key Financials": "audited versus management accounts P&L balance sheet cash flow reconciliation revenue recognition receivable aging inventory write downs EBITDA to CFO bridge forecast versus actual assumptions covenant headroom",
    "Transaction / Trading Multiples": "enterprise value equity value net debt peer selection comparable rejection matching period margin growth transaction date cycle trading range DCF sensitivity management valuation gap",
    "Risk Factors": "documented loss breach near miss leading indicator downside sensitivity mitigation effectiveness insurance exclusion owner unresolved diligence contradiction",
    "Investment Rationale": "customer evidence repeat purchase market share gain pricing power contribution margin cash conversion moat durability failed hypothesis contrary evidence valuation support",
    "Exit Considerations": "realized sector exits buyer appetite transaction multiples preference stack dilution future capital timing IPO eligibility strategic fit downside proceeds",
    "Next Steps": "unresolved contradiction missing primary record customer supplier reference request plant visit audit reconciliation legal opinion tax assessment decision gate test owner due date",
}

SECTION_RETRIEVAL_DISPLAY_DATA = {
    "Executive Summary": "historical forecast KPI scorecard period unit actual budget management projection source table",
    "Company Details": "product segment sales mix customer channel concentration facility capacity utilization supplier schedule period unit source table",
    "Promoter and Management Details": "management roster ownership option grants executive tenure budget delivery board committee related party schedule source table",
    "Industry Overview": "market size share estimate year geography methodology named competitor price capacity demand series source table",
    "Transaction Details": "term sheet sources and uses cap table fully diluted share count security rights debt maturity valuation bridge source schedule",
    "Key Financials": "audited multi-year income statement balance sheet cash flow statement actual budget forecast spreadsheet rows and cells revenue gross profit EBITDA PAT operating cash flow cash debt receivables inventory payables capex consistent currency scale period standalone consolidated basis",
    "Transaction / Trading Multiples": "peer trading multiple transaction precedent dated valuation enterprise equity value net debt revenue EBITDA growth margin period source table",
    "Risk Factors": "risk register loss history exposure magnitude covenant headroom insurance limit concentration sensitivity scenario source schedule",
    "Investment Rationale": "thesis proof repeat customer economics segment margin cohort retention counterevidence forecast assumption source series",
    "Exit Considerations": "entry and exit capitalization preference waterfall dilution proceeds multiple MOIC IRR timing sensitivity source model",
    "Next Steps": "open diligence issue named missing record discrepancy test threshold owner priority dependency source evidence",
}


def build_section_retrieval_template(title: str) -> str:
    """Build an editable semantic query for the section's underwriting evidence."""
    guidance = BULK3_SECTION_INSTRUCTIONS[title]
    terms = SECTION_RETRIEVAL_TERMS[title]
    tests = SECTION_RETRIEVAL_TESTS[title]
    display_data = SECTION_RETRIEVAL_DISPLAY_DATA[title]
    return (
        f"{{{{ deal_title }}}}. Internal investment committee report section: "
        f"{{{{ section_title }}}}. {guidance} Relevant evidence: {terms}. "
        f"Evidence that tests or challenges the investment case: {tests}. "
        f"Source tables and comparable data for the report: {display_data}. "
        "Find primary records, historical comparisons, management assumptions, "
        "independent corroboration, contrary facts, missing inputs and source conflicts. "
        "Preserve exact values, periods, units, actual versus forecast status, "
        "source names and locations, and the evidence needed to explain why a "
        "finding changes the investment decision."
    )


def build_industry_deal_comparison_template() -> str:
    """Semantic query for the Industry Overview's internal peer-evidence step."""
    return (
        "{{ deal_title }}. {{ section_title }}. Find source-backed companies in our deal "
        "database with similar products, buyers, use cases, distribution or business "
        "models. Rank substantive passages about those overlaps and differences, "
        "pricing, capacity, customer retention, growth, margins, market position and "
        "competitive wins or losses. Also retrieve company-level financial and operating "
        "evidence, especially source tables for revenue, sales, gross profit and margin, "
        "EBITDA, PAT, customer counts and scale. Search all indexed deal documents "
        "semantically without an industry filter or limiting retrieval to named peers. "
        "Preserve exact values, currency, units, periods, actual versus forecast status, "
        "contrary evidence and precise source locations. Rank by business comparability "
        "and evidentiary value. Semantic similarity alone makes a company a peer "
        "candidate, not a confirmed competitor."
    )


class ICReportSectionEvidenceService:
    """Build a distinct, bounded evidence pack for each IC report section."""

    def __init__(
        self,
        *,
        deal,
        documents,
        embedding_service=None,
        candidate_limit: int | None = None,
        max_chunks: int | None = None,
        max_tokens: int | None = None,
        min_chunks_per_document: int | None = None,
    ):
        self.deal = deal
        self.documents = list(documents)
        self.embedding_service = embedding_service or EmbeddingService()
        self.candidate_limit = max(
            1,
            int(candidate_limit or getattr(settings, "VDR_REPORT_SECTION_CANDIDATES", 320)),
        )
        self.max_chunks = max(
            1,
            int(max_chunks or getattr(settings, "VDR_REPORT_SECTION_MAX_CHUNKS", 240)),
        )
        self.max_tokens = max(
            4_000,
            int(max_tokens or getattr(settings, "VDR_REPORT_SECTION_EVIDENCE_TOKENS", 36_000)),
        )
        self.min_chunks_per_document = max(
            1,
            int(
                min_chunks_per_document
                or getattr(settings, "VDR_REPORT_SECTION_MIN_CHUNKS_PER_DOCUMENT", 8)
            ),
        )
        self.source_ids = [str(document.id) for document in self.documents]
        self.source_hashes = {}
        for document in self.documents:
            manifest = getattr(document, "extraction_manifest", None) or {}
            self.source_hashes[str(document.id)] = manifest.get("content_sha256") or manifest.get("sha256")
        self.document_titles = {str(document.id): document.title for document in self.documents}
        self.document_urls = {
            str(document.id): self._document_source_url(document)
            for document in self.documents
        }
        self.section_stats: dict[str, dict] = {}
        self._formula_graphs = {}

    @staticmethod
    def _safe_http_url(value) -> str:
        url = str(value or "").strip()
        try:
            parsed = urlsplit(url)
            if parsed.scheme.lower() not in {"http", "https"}:
                return ""
            if (parsed.hostname or "").lower() in {"example.com", "example.org", "example.net"}:
                return ""
            return url
        except ValueError:
            return ""

    @classmethod
    def _document_source_url(cls, document) -> str:
        direct = cls._safe_http_url(getattr(document, "file_url", None))
        if direct:
            return direct
        evidence = getattr(document, "evidence_json", None)
        source_metadata = evidence.get("source_metadata", {}) if isinstance(evidence, dict) else {}
        return cls._safe_http_url(
            source_metadata.get("source_url") or source_metadata.get("webUrl")
        )

    @staticmethod
    def _location_details(metadata: dict) -> dict:
        details = {
            "kind": str(metadata.get("chunk_kind") or "document_text"),
            "source_location": metadata.get("source_location"),
            "section": metadata.get("section"),
            "sheet_name": metadata.get("sheet_name"),
            "page": metadata.get("page"),
            "slide": metadata.get("slide"),
            "row_start": metadata.get("row_start"),
            "row_end": metadata.get("row_end"),
            "column_start": metadata.get("column_start"),
            "column_end": metadata.get("column_end"),
            "cell_range": metadata.get("cell_range"),
        }
        return {key: value for key, value in details.items() if value not in (None, "")}

    @classmethod
    def _location(cls, metadata: dict) -> str:
        details = cls._location_details(metadata)
        sheet_name = str(details.get("sheet_name") or "").strip()
        cell_range = str(details.get("cell_range") or "").strip()
        if not cell_range and details.get("row_start") not in (None, ""):
            row_start = details["row_start"]
            row_end = details.get("row_end") or row_start
            column_start = str(details.get("column_start") or "A")
            column_end = str(details.get("column_end") or column_start)
            cell_range = f"{column_start}{row_start}:{column_end}{row_end}"
        if sheet_name and cell_range:
            return f"{sheet_name}!{cell_range}"
        if sheet_name:
            return f"sheet {sheet_name}"
        if details.get("page") not in (None, ""):
            return f"p. {details['page']}"
        if details.get("slide") not in (None, ""):
            return f"slide {details['slide']}"
        if details.get("section") not in (None, ""):
            return f"section {details['section']}"
        source_location = details.get("source_location")
        if isinstance(source_location, dict):
            return ", ".join(
                f"{item_key} {item_value}"
                for item_key, item_value in source_location.items()
                if item_value not in (None, "")
            )
        return str(source_location or "").strip()

    def _citation(self, chunk: DocumentChunk, *, rank: int) -> dict:
        metadata = dict(chunk.metadata or {})
        source_id = str(chunk.source_id)
        graph = self._formula_graph(source_id)
        resolved_metric_address = None
        if graph and metadata.get('chunk_kind') == 'metric':
            try:
                metric = json.loads(str(chunk.content or ''))
                match = re.fullmatch(r"'?([^!,]+?)'?(?:!|,\s*)\$?([A-Za-z]{1,3})\$?([1-9]\d*)", str(metric.get('source_location') or '').strip())
                if match:
                    sheet = graph.sheet_names.get(match[1].casefold())
                    address = match[2].upper() + match[3]
                    cell = graph.cells.get((sheet, address)) or {}
                    saved = cell.get('cached_value') if graph.formula(cell) else cell.get('value')
                    advertised = Decimal(str(metric.get('value')).replace(',', ''))
                    if saved is not None and not isinstance(saved, bool) and advertised.is_finite() and advertised == Decimal(str(saved)):
                        metadata.update(sheet_name=sheet, row_start=int(match[3]), row_end=int(match[3]),
                            column_start=match[2].upper(), column_end=match[2].upper(), cell_range=address)
                        resolved_metric_address = address
            except (ValueError, TypeError, InvalidOperation, AttributeError):
                pass
        title = str(self.document_titles.get(source_id) or metadata.get("title") or source_id).strip()
        location = self._location(metadata)
        label_title = title.replace("[", "\\[").replace("]", "\\]")
        label = f"{label_title}, {location}" if location else label_title
        url = self.document_urls.get(source_id) or ""
        visible_cells = sorted(set(re.findall(r"(?<![A-Za-z0-9_])([A-Z]{1,3}[1-9]\d*)\s*=", str(chunk.content or ""))))
        if resolved_metric_address:
            visible_cells = [resolved_metric_address]
        financial_cells = {}
        sheet = metadata.get("sheet_name")
        if graph and sheet in graph.by_sheet:
            from openpyxl.utils.cell import coordinate_to_tuple
            from deals.services.spreadsheet_dependencies import is_financial_period_label
            if not hasattr(self, "_financial_unit_cache"):
                self._financial_unit_cache = {}
            unit_key = (source_id, sheet)
            if unit_key not in self._financial_unit_cache:
                unit_labels = []
                for _, cell in graph.by_sheet[sheet]:
                    value = cell.get("cached_value") if graph.formula(cell) else cell.get("value")
                    if isinstance(value, str) and len(value) <= 100 and re.search(r"₹|\b(?:crores?|lakhs?|lacs?|millions?|thousands?|INR|USD|rupees?)\b", value, re.I):
                        unit_labels.append(value)
                # Some native workbooks declare unscaled currency on their
                # input/revenue schedules, with no repeated statement heading.
                # Only inherit a single explicit base currency; mixed currencies
                # or any scaled schedule keep their own worksheet context.
                if not unit_labels:
                    workbook_labels = []
                    for cells in graph.by_sheet.values():
                        for _, cell in cells:
                            value = cell.get('cached_value') if graph.formula(cell) else cell.get('value')
                            if isinstance(value, str) and len(value) <= 100 and re.search(r'₹|\$|€|£|\b(?:INR|USD|EUR|GBP|JPY|CAD|AUD|rupees?|crores?|lakhs?|lacs?|millions?|thousands?)\b', value, re.I):
                                workbook_labels.append(value)
                    currencies = set()
                    for label in workbook_labels:
                        if re.search(r'₹|\b(?:INR|rupees?)\b', label, re.I): currencies.add('INR')
                        if re.search(r'\bUSD\b', label, re.I): currencies.add('USD')
                        if re.search(r'€|£|\b(?:EUR|GBP|JPY|CAD|AUD)\b', label, re.I): currencies.add('other_currency')
                        if '$' in label and not re.search(r'\bUSD\b', label, re.I): currencies.add('ambiguous_dollar')
                    if len(currencies) == 1 and currencies <= {'INR', 'USD'} and not any(re.search(r'\b(?:crores?|cr|lakhs?|lacs?|millions?|mn|mln|thousands?|000)\b', label, re.I) for label in workbook_labels):
                        unit_labels = workbook_labels
                self._financial_unit_cache[unit_key] = unit_labels
            unit_labels = self._financial_unit_cache[unit_key]
            if not hasattr(self, '_financial_period_scope_cache'):
                self._financial_period_scope_cache = {}
            if unit_key not in self._financial_period_scope_cache:
                dates = {str(label)[5:10] for (name, _), items in graph.column_labels.items() if name == sheet
                    for header_row, _, label in items if header_row <= 20 and re.match(r'20\d{2}-\d{2}-\d{2}', str(label))}
                self._financial_period_scope_cache[unit_key] = 'monthly' if len(dates) > 1 else 'annual'
            for address in visible_cells:
                cell = graph.cells.get((sheet, address)) or {}
                value = cell.get("cached_value") if graph.formula(cell) else cell.get("value")
                if isinstance(value, str):
                    literal = value.strip()
                    if not re.fullmatch(r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?', literal):
                        continue
                    try:
                        numeric_value = Decimal(literal)
                    except InvalidOperation:
                        continue
                    if not numeric_value.is_finite():
                        continue
                    value = format(numeric_value, 'f')
                if not isinstance(value, (int, float, str)) or isinstance(value, bool):
                    continue
                if not Decimal(str(value)).is_finite():
                    continue
                row, column = coordinate_to_tuple(address)
                labels = [(c, label) for c, _, label in graph.row_labels.get((sheet, row), []) if c < column]
                unit_pattern = r'^(?:\(?figures?\s+in\s+)?(?:INR|USD|EUR|GBP|Rs\.?|₹|\$)?\s*(?:Cr|crores?|Mn|millions?|lakhs?|lacs?|thousands?|000)?\)?$'
                row_units = [label for _, label in labels if re.fullmatch(unit_pattern, label.strip(), re.I) and label.strip()]
                metric_labels = [(c, label) for c, label in labels if label not in row_units]
                # A unit selector's dropdown options are not the statement unit.
                # Prefer the explicit unit on this metric row, then a complete
                # currency-and-scale declaration on the statement itself.
                declared_units = [label for label in unit_labels
                    if re.search(r'₹|\b(?:INR|USD|EUR|GBP|Rs)\b', label, re.I)
                    and re.search(r'\b(?:Cr|crores?|Mn|millions?|lakhs?|lacs?|thousands?|000)\b', label, re.I)]
                selected_units = list(dict.fromkeys(row_units or declared_units or unit_labels))
                periods = [(r, label) for r, _, label in graph.column_labels.get((sheet, column), []) if r < row and
                    is_financial_period_label(label)]
                named_periods = [(r,label) for r,label in periods if re.match(r'^(?:FY|CY|AY)\b|^(?:FY|CY|AY)\d',label,re.I)]
                from deals.services.financial_snapshot import period_from_headers
                column_headers = [
                    (r, label) for r, _, label in graph.column_labels.get((sheet, column), [])
                    if r < row and (is_financial_period_label(label) or re.search(
                        r"\b(?:FY|CY|AY|Q[1-4]|H[12]|actual|forecast|budget|projected|annual|year ended|YTD|LTM)",
                        label, re.I))
                ]
                resolved_period = period_from_headers([label for _, label in sorted(column_headers)[-4:]])
                financial_cells[address] = {"value": value, "row_label": max(metric_labels)[1] if metric_labels else "",
                    "period": max(named_periods or periods)[1] if periods else "", "unit_labels": selected_units,
                    'period_scope': resolved_period['scope'], 'resolved_period': resolved_period,
                    "number_format": cell.get("number_format") or "", "formula": graph.formula(cell)}
                from .report_financial_format import prepared_display_values
                prepared = prepared_display_values(financial_cells[address])
                if prepared:
                    financial_cells[address]['derived_display_values'] = prepared
        return {
            "rank": rank,
            "document_id": source_id,
            "title": title,
            "url": url,
            "location": location,
            "locator": self._location_details(metadata),
            "source_hash": metadata.get("source_hash"),
            "current_source_hash": self.source_hashes.get(source_id),
            "retrieval_sources": getattr(chunk, "retrieval_sources", []),
            "lexical_relaxed": getattr(chunk, "lexical_relaxed", False),
            "visible_cells": visible_cells,
            "financial_cells": financial_cells,
            "inline": f"[{label}](<{url}>)" if url else label,
            "reference": f"[{label_title}](<{url}>)" if url else label_title,
        }

    def _query(self, title: str) -> str:
        from ai_orchestrator.services.bulk_prompt_contracts import IC_REPORT_SECTION_STAGE_KEYS

        stage_key = f"retrieval_{IC_REPORT_SECTION_STAGE_KEYS[title]}"
        try:
            _, query, _ = PipelineRegistryService.render_prompt_stage(
                "ic_report_generation",
                stage_key,
                deal_title=self.deal.title,
                section_title=title,
            )
        except ObjectDoesNotExist:
            PipelineRegistryService.ensure_report_pipeline_defaults()
            _, query, _ = PipelineRegistryService.render_prompt_stage(
                "ic_report_generation",
                stage_key,
                deal_title=self.deal.title,
                section_title=title,
            )
        return query

    def _current_source(self, chunk):
        expected = self.source_hashes.get(str(chunk.source_id))
        actual = (chunk.metadata or {}).get("source_hash")
        return (str(chunk.source_id) in self.document_titles and chunk.source_type == "document"
                and not (actual and expected and actual != expected))

    def _fallback_chunks(self) -> list[DocumentChunk]:
        if not self.source_ids:
            return []
        return list(
            DocumentChunk.objects.filter(
                deal=self.deal,
                source_type="document",
                source_id__in=self.source_ids,
            )
            .exclude(content="")
            .order_by("source_id", "created_at")[: self.candidate_limit]
        )

    @staticmethod
    def _identity(chunk: DocumentChunk) -> str:
        normalized = " ".join(str(chunk.content or "").split()).casefold()
        meta = chunk.metadata or {}
        location = [str(chunk.source_id), *(meta.get(key) for key in (
            "source_hash", "page", "sheet_name", "cell_range", "slide", "source_location"
        ))]
        return hashlib.sha256(json.dumps([location, normalized], default=str, sort_keys=True).encode()).hexdigest()

    def _select(self, candidates: list[DocumentChunk], *, token_budget: int | None = None) -> list[DocumentChunk]:
        eligible = [
            chunk
            for chunk in candidates
            if self._current_source(chunk)
        ]
        if not eligible:
            return []

        # Keep any single spreadsheet from swallowing the complete context while
        # still allowing it to dominate a financial section when it ranks well.
        per_document_cap = max(4, int(self.max_chunks * 0.70))
        selected: list[DocumentChunk] = []
        source_counts: Counter[str] = Counter()
        seen_content: set[str] = set()
        used_tokens = 0
        budget = int(self.max_tokens if token_budget is None else token_budget)

        def add(chunk: DocumentChunk) -> bool:
            nonlocal used_tokens
            if len(selected) >= self.max_chunks:
                return False
            source_id = str(chunk.source_id)
            identity = self._identity(chunk)
            if identity in seen_content or source_counts[source_id] >= per_document_cap:
                return False
            block = self._format_chunk(chunk, rank=len(selected) + 1)
            block_tokens = estimate_tokens(block) + 2
            if selected and used_tokens + block_tokens > budget:
                return False
            if not selected and block_tokens > budget:
                return False
            selected.append(chunk)
            seen_content.add(identity)
            source_counts[source_id] += 1
            used_tokens += block_tokens
            return True

        by_source = {
            source_id: [chunk for chunk in eligible if str(chunk.source_id) == source_id]
            for source_id in self.source_ids
        }
        for offset in range(self.min_chunks_per_document):
            for source_id in self.source_ids:
                source_candidates = by_source.get(source_id) or []
                if offset < len(source_candidates):
                    add(source_candidates[offset])

        for chunk in eligible:
            add(chunk)
            if len(selected) >= self.max_chunks:
                break
        return selected

    def _format_chunk(self, chunk: DocumentChunk, *, rank: int) -> str:
        metadata = chunk.metadata or {}
        citation = self._citation(chunk, rank=rank)
        header = [
            f"Retrieval block R{rank:03d}",
            f"Citation marker: [R{rank:03d}] (use exactly for supported claims)",
            f"Document: {citation['title']}",
            f"Evidence type: {metadata.get('chunk_kind') or 'document text'}",
        ]
        if citation["location"]:
            header.append(f"Location: {citation['location']}")
        if citation["locator"].get("sheet_name") and citation["locator"].get("cell_range"):
            header.append(
                "For a narrower spreadsheet citation, cite only cells visible in this block as "
                f"[R{rank:03d}@'{str(citation['locator']['sheet_name']).replace(chr(39), chr(39) * 2)}'!"
                f"{citation['locator']['cell_range']}]"
            )
        primary = citation.get('financial_cells') or {}
        if metadata.get('chunk_kind') == 'spreadsheet_financial_statement_row':
            # Unit conversions and full formula graphs are stored in citations;
            # don't repeat them in every primary row's prompt representation.
            primary = {address: {key:value for key,value in fact.items() if key in {'value','row_label','period','resolved_period','period_scope','unit_labels'}} for address,fact in primary.items()}
        facts = ('\nPrimary saved cell facts (this worksheet only; derived_display_values are exact application-computed '
                 'unit conversions of the saved values, not new source facts):\n' + json.dumps(primary, ensure_ascii=False)) if primary else ''
        from .report_financial_format import source_unit_conversion_notes
        content = str(chunk.content or "").strip()
        conversions = source_unit_conversion_notes(content, metadata.get('chunk_kind') or 'document_text')
        return " | ".join(header) + "\n" + content + facts + conversions

    def _formula_graph(self, source_id: str):
        if source_id not in self._formula_graphs:
            from deals.services.spreadsheet_dependencies import WorkbookFormulaGraph

            document = next((d for d in self.documents if str(d.id) == source_id), None)
            manifest = getattr(document, "extraction_manifest", None) or {}
            self._formula_graphs[source_id] = WorkbookFormulaGraph(manifest) if manifest.get("sheets") else None
        return self._formula_graphs[source_id]

    def _formula_dependencies(self, selected, *, token_budget: int):
        roots_by_source = {}
        sheets_by_source = {}
        for chunk in selected:
            source_id = str(chunk.source_id)
            graph = self._formula_graph(source_id)
            if graph:
                roots_by_source.setdefault(source_id, []).extend(graph.roots_in_range(chunk.metadata or {}))
                sheet = (chunk.metadata or {}).get("sheet_name")
                if sheet in graph.by_sheet:
                    sheets_by_source.setdefault(source_id, set()).add(sheet)
        additions, notes = [], []
        used_tokens = 0
        header_budget = min(4096, token_budget // 3)
        header_pattern = re.compile(r"\b(?:FY\s*\d{2,4}[AEF]?|CY\s*\d{2,4}[AEF]?|20\d{2}|actuals?|projected|forecasts?|crores?|lakhs?|millions?|thousands?|currency|units|INR|USD)\b", re.I)
        for source_id, sheets in sheets_by_source.items():
            graph = self._formula_graph(source_id)
            for sheet in sorted(sheets):
                keys = [(sheet, address) for address, cell in graph.by_sheet[sheet]
                        if isinstance(value := (cell.get("cached_value") if graph.formula(cell) else cell.get("value")), str)
                        and len(value) <= 100 and header_pattern.search(value)]
                if not keys:
                    continue
                keys = keys[:50]
                rows = [int(re.search(r"\d+$", address).group()) for _, address in keys]
                columns = [re.match(r"[A-Z]+", address).group() for _, address in keys]
                from openpyxl.utils.cell import column_index_from_string
                first = min(columns, key=column_index_from_string)
                last = max(columns, key=column_index_from_string)
                chunk = SimpleNamespace(source_type="document", source_id=source_id,
                    content="Extracted schedule period and unit labels. Match these headers to the value's own worksheet column; do not transfer column letters between sheets.\n" +
                        "\n".join(graph.render_cell(key) for key in keys),
                    metadata={"chunk_kind": "spreadsheet_schedule_headers", "sheet_name": sheet,
                        "row_start": min(rows), "row_end": max(rows), "column_start": first, "column_end": last,
                        "cell_range": f"{first}{min(rows)}:{last}{max(rows)}"})
                cost = estimate_tokens(self._format_chunk(chunk, rank=len(selected) + len(additions) + 1)) + 2
                if used_tokens + cost <= header_budget:
                    additions.append(chunk)
                    used_tokens += cost
                else:
                    notes.append(f"{self.document_titles[source_id]}: additional schedule headers omitted at context token budget")
        # Ensure the model sees statement values themselves, not only semantic
        # summaries or header chunks. This uses extracted rows for every workbook.
        financial_label = re.compile(r"^(?:(?:total |net |operating )?(?:revenues?|sales|turnover)|total income|net profit|revenue from operations|cost of goods sold|(?:total )?cost of revenue|gross profit|(?:total )?operating expenses|EBITDA|EBIT|depreciation(?:.*amortization)?|finance costs?|interest expenses?|other income|exceptional items?|(?:profit before tax|profit after tax)(?:\s*\((?:PBT|PAT)\))?|PBT|PAT|(?:income )?tax(?: expense)?)$", re.I)
        anchor_budget = min(8192, token_budget * 2 // 3)
        for source_id, sheets in sheets_by_source.items():
            graph = self._formula_graph(source_id)
            # Annual summary statements can be on a different worksheet from
            # the ranked monthly schedules. Include actual statement rows from
            # the workbook rather than trusting generated table summaries.
            def statement_order(sheet):
                labels = [str(label) for (name, _), items in graph.column_labels.items()
                    if name == sheet for _, _, label in items]
                annual_years = {label.casefold() for label in labels if re.fullmatch(r'FY\s*\d{2,4}[AEFP]?', label, re.I)}
                dated_columns = sum(bool(re.match(r'20\d{2}-\d{2}-\d{2}', label)) for label in labels)
                return -len(annual_years), dated_columns, sheet
            ordered_sheets = sorted(graph.by_sheet, key=statement_order)
            for sheet in ordered_sheets:
                statement_rows = [(row, labels) for (name, row), labels in graph.row_labels.items()
                                  if name == sheet and any(financial_label.fullmatch(label.strip()) for _, _, label in labels)]
                for row, labels in statement_rows:
                    keys = [(sheet, address) for address, cell in graph.by_sheet[sheet]
                            if int(re.search(r"\d+$", address).group()) == row and "%" not in str(cell.get("number_format") or "")]
                    if len(keys) < 2:
                        continue
                    from openpyxl.utils.cell import column_index_from_string
                    columns = [re.match(r"[A-Z]+", address).group() for _, address in keys]
                    first = min(columns, key=column_index_from_string)
                    last = max(columns, key=column_index_from_string)
                    chunk = SimpleNamespace(source_type="document", source_id=source_id,
                        content="Recorded financial statement row. Use its own saved value, year and unit for model figures; do not substitute rounded teaser figures or another schedule's metric. Saved Excel results are not recalculated.\n" +
                            "\n".join(graph.render_cell(key) for key in keys),
                        metadata={"chunk_kind": "spreadsheet_financial_statement_row", "sheet_name": sheet,
                            "row_start": row, "row_end": row, "column_start": first, "column_end": last,
                            "cell_range": f"{first}{row}:{last}{row}"})
                    cost = estimate_tokens(self._format_chunk(chunk, rank=len(selected) + len(additions) + 1)) + 2
                    if used_tokens + cost <= anchor_budget:
                        additions.append(chunk)
                        used_tokens += cost
                    else:
                        notes.append(f"{self.document_titles[source_id]}: additional financial statement rows omitted at context token budget")
        for source_id, roots in roots_by_source.items():
            if not roots:
                continue
            graph = self._formula_graph(source_id)
            traced = graph.precedents(roots)
            notes.extend(f"{self.document_titles[source_id]}: {w}" for w in traced["warnings"])
            names = graph.named_range_text()
            if names:
                lines = []
                for line in names.splitlines():
                    if estimate_tokens("\n".join([*lines, line])) > min(2_000, token_budget // 4):
                        notes.append(f"{self.document_titles[source_id]}: additional defined names omitted at context budget")
                        break
                    lines.append(line)
                if lines:
                    chunk = SimpleNamespace(source_type="document", source_id=source_id,
                        content="Extracted workbook defined names:\n" + "\n".join(lines),
                        metadata={"chunk_kind": "spreadsheet_defined_names", "source_location": "Workbook defined names"})
                    cost = estimate_tokens(self._format_chunk(chunk, rank=len(selected) + len(additions) + 1)) + 2
                    if used_tokens + cost <= token_budget:
                        additions.append(chunk)
                        used_tokens += cost
            for sheet, address in traced["cells"]:
                match = re.fullmatch(r"([A-Z]+)(\d+)", address)
                row = int(match.group(2))
                chunk = SimpleNamespace(
                    source_type="document", source_id=source_id,
                    content="Formula precedent from the same extracted workbook:\n" + graph.render_cell((sheet, address)),
                    metadata={"chunk_kind": "spreadsheet_formula_precedent", "sheet_name": sheet,
                              "row_start": row, "row_end": row, "column_start": match.group(1),
                              "column_end": match.group(1), "cell_range": f"{address}:{address}"},
                )
                cost = estimate_tokens(self._format_chunk(chunk, rank=len(selected) + len(additions) + 1)) + 2
                if used_tokens + cost > token_budget:
                    notes.append(f"{self.document_titles[source_id]}: additional formula precedents omitted at context token budget")
                    break
                additions.append(chunk)
                used_tokens += cost
        return additions, list(dict.fromkeys(notes))

    def _primary_financial_chunks(self):
        """Statement rows precede semantic summaries, across every source workbook."""
        from deals.services.financial_snapshot import ALIASES, clean, PNL_KEYS
        chunks = []
        for document in self.documents:
            graph = self._formula_graph(str(document.id))
            if not graph:
                continue
            by_row = {}
            for sheet, items in graph.by_sheet.items():
                for address, cell in items:
                    by_row.setdefault((sheet, int(re.search(r'\d+$', address)[0])), []).append((address, cell))
            for (sheet, row), labels in graph.row_labels.items():
                metrics = [ALIASES.get(clean(label)) for _, _, label in labels]
                if not any(metric in PNL_KEYS for metric in metrics):
                    continue
                keys = by_row.get((sheet, row), [])
                if not keys:
                    continue
                from openpyxl.utils.cell import coordinate_to_tuple, get_column_letter
                first = min(coordinate_to_tuple(a)[1] for a,_ in keys)
                last = max(coordinate_to_tuple(a)[1] for a,_ in keys)
                location = '%s%d:%s%d' % (get_column_letter(first), row, get_column_letter(last), row)
                chunk = SimpleNamespace(source_type='document', source_id=str(document.id),
                    content='Primary financial statement cells. Preserve their source periods and units.\n' +
                        '\n'.join('%s=%s' % (address, json.dumps(cell.get('cached_value') if graph.formula(cell) else cell.get('value'), default=str)) for address,cell in keys),
                    metadata={'chunk_kind': 'spreadsheet_financial_statement_row', 'sheet_name': sheet,
                        'row_start': row, 'row_end': row, 'column_start': get_column_letter(first), 'column_end': get_column_letter(last), 'cell_range': location})
                is_statement = bool(re.fullmatch(r'P&L|PL|IS|Income Statement|Summary|Channel Mix', sheet, re.I))
                revenue = 'revenue' in metrics
                chunks.append((not is_statement, not revenue, str(document.id), sheet, row, chunk))
        return [item[-1] for item in sorted(chunks, key=lambda item: item[:-1])]

    def retrieve(self, title: str, *, rewrite_query: str = "") -> dict:
        financial_snapshot = None
        original_budget = self.max_tokens
        if title == 'Key Financials' and getattr(self.deal, 'pk', None):
            from deals.services.financial_snapshot import snapshot_for_deal, render_main_table
            financial_snapshot = snapshot_for_deal(self.deal)
            snapshot_citations = {}
            table, _ = render_main_table(financial_snapshot, snapshot_citations)
            reserve = estimate_tokens(table or '') + sum(estimate_tokens(json.dumps({'cell': c['snapshot_cell'], 'inputs': c['snapshot_facts']}, default=str)) for c in snapshot_citations.values()) + 2048
            self.max_tokens = max(4000, original_budget - reserve)
        from .report_competitor_evidence import saved_competitor_blocks
        competitor_blocks = saved_competitor_blocks(self.deal, title,
            max_tokens=min(12_000, int(self.max_tokens * 0.20)))
        competitor_reserve = sum(estimate_tokens(block['text']) + 160 for block in competitor_blocks)
        self.max_tokens -= competitor_reserve
        query = self._query(title)
        if rewrite_query:
            query += f"\nAnalyst rewrite focus: {rewrite_query}"
        strategy = "hybrid_pgvector_fts"
        try:
            candidates = self.embedding_service.search_global_chunks(
                query,
                limit=self.candidate_limit,
                deal_ids=[str(self.deal.id)],
                source_ids=self.source_ids,
                source_types=["document"],
                rerank=False,
            )
        except Exception:
            candidates = []
        present_source_ids = {
            str(chunk.source_id)
            for chunk in candidates
            if chunk.source_type == "document"
        }
        supplemented_document_ids = []
        for source_id in self.source_ids:
            if source_id in present_source_ids:
                continue
            try:
                supplement = self.embedding_service.search_global_chunks(
                    query,
                    limit=max(self.min_chunks_per_document * 3, 24),
                    deal_ids=[str(self.deal.id)],
                    source_ids=[source_id],
                    source_types=["document"],
                    rerank=False,
                )
            except Exception:
                supplement = []
            if supplement:
                candidates.extend(supplement)
                supplemented_document_ids.append(source_id)
        if not candidates:
            strategy = "ordered_index_fallback"
            candidates = self._fallback_chunks()
        if title == 'Key Financials':
            candidates = [chunk for chunk in candidates if (chunk.metadata or {}).get('chunk_kind') not in {'table_summary', 'claim', 'metric'}]
            if not candidates:
                candidates = [chunk for chunk in self._fallback_chunks()
                    if (chunk.metadata or {}).get('chunk_kind') not in {'table_summary', 'claim', 'metric'}]

        candidates = [chunk for chunk in candidates if self._current_source(chunk)]
        depth = min(len(candidates), max(0, int(getattr(settings, "VDR_REPORT_RERANK_DEPTH", 0))))
        if depth and self.embedding_service.reranker_model:
            ranked = self.embedding_service._model_rerank_chunks(candidates[:depth], query=query, limit=depth)
            if ranked:
                candidates = ranked + candidates[depth:]
                strategy += "_reranked"

        comparison = None
        if title == 'Industry Overview' or (title == 'Executive Summary' and getattr(self.deal, 'pk', None)):
            from ai_orchestrator.services.industry_deal_comparison import IndustryDealComparisonService

            try:
                _, comparison_query, _ = PipelineRegistryService.render_prompt_stage(
                    "ic_report_generation",
                    "industry_our_deal_comparison",
                    deal_title=self.deal.title,
                    section_title=title,
                )
            except ObjectDoesNotExist:
                PipelineRegistryService.ensure_report_pipeline_defaults()
                _, comparison_query, _ = PipelineRegistryService.render_prompt_stage(
                    "ic_report_generation",
                    "industry_our_deal_comparison",
                    deal_title=self.deal.title,
                    section_title=title,
                )
            comparison = IndustryDealComparisonService(
                deal=self.deal, embedding_service=self.embedding_service
            ).retrieve(comparison_query, use_taxonomy=title == 'Executive Summary')

        comparison_budget = min(16_000, int(self.max_tokens * 0.45)) if comparison and comparison["chunks"] else 0
        has_workbooks = any((getattr(d, "extraction_manifest", None) or {}).get("sheets") for d in self.documents)
        dependency_budget = min(16_384, int((self.max_tokens - comparison_budget) * 0.20)) if has_workbooks else 0
        primary_selected = []
        pending_primary = []
        if title == 'Key Financials':
            primaries = self._primary_financial_chunks()
            primary_budget = int((self.max_tokens - dependency_budget) * .60)
            primary_used = 0
            for chunk in primaries:
                cost = estimate_tokens(self._format_chunk(chunk, rank=len(primary_selected)+1)) + 2
                if primary_used + cost <= primary_budget:
                    primary_selected.append(chunk); primary_used += cost
                else:
                    pending_primary.append({'document_id': str(chunk.source_id), 'sheet': chunk.metadata['sheet_name'], 'range': chunk.metadata['cell_range']})
        else:
            primary_used = 0
        semantic = self._select(candidates, token_budget=self.max_tokens - comparison_budget - dependency_budget - primary_used)
        selected = primary_selected + [chunk for chunk in semantic if self._identity(chunk) not in {self._identity(c) for c in primary_selected}]
        if not selected:
            raise ValueError(f"No indexed document chunks were available for report section '{title}'.")
        dependency_chunks, dependency_notes = self._formula_dependencies(selected, token_budget=dependency_budget)
        selected.extend(dependency_chunks)
        context = "\n\n".join(
            self._format_chunk(chunk, rank=index)
            for index, chunk in enumerate(selected, start=1)
        )
        citations = {
            str(index): self._citation(chunk, rank=index)
            for index, chunk in enumerate(selected, start=1)
        }
        if dependency_chunks or dependency_notes:
            note_header = (
                "Workbook formula interpretation: formulas and precedent cells are extracted evidence. "
                "Saved Excel results are not recalculated here and may be stale. Follow cross-sheet "
                "inputs and cite each supplied block. Do not infer missing, dynamic or external inputs."
            )
            remaining = self.max_tokens - comparison_budget - estimate_tokens(context) - 20
            note_text = note_header
            for note in dependency_notes:
                candidate = note_text + "\n- " + note
                if estimate_tokens(candidate) > max(0, remaining):
                    break
                note_text = candidate
            if estimate_tokens(note_text) <= max(0, remaining):
                context += "\n\n" + note_text
        comparison_selected = []
        if comparison_budget:
            source_info = comparison["source_info"]
            for source_id, info in source_info.items():
                self.document_titles[source_id] = info["title"]
                self.document_urls[source_id] = self._safe_http_url(info["url"])
            remaining = self.max_tokens - estimate_tokens(context) - 50
            company_counts: Counter[str] = Counter()
            seen = {self._identity(chunk) for chunk in selected}
            ranked = comparison["chunks"]
            # Preserve semantic rank and cap any one company's share of the pack.
            for chunk in ranked:
                info = source_info[str(chunk.source_id)]
                company = info["company"]
                identity = self._identity(chunk)
                if identity in seen or company_counts[company] >= 6 or len(comparison_selected) >= 48:
                    continue
                rank = len(selected) + len(comparison_selected) + 1
                block = (
                    f"Peer company: {company} | Database relationship: {info['relationship']}\n"
                    + self._format_chunk(chunk, rank=rank)
                )
                if title == 'Executive Summary' and info.get('internal_deal_record'):
                    block += ('\nInternal deal record for the Similar companies we have seen table. '
                              'Use received_at as the seen date when supplied; recorded_at is only the system record date. '
                              'Use recorded status and team comments for Our view; do not invent an investment decision.\n'
                              + json.dumps(info['internal_deal_record'], ensure_ascii=False))
                cost = estimate_tokens(block) + 2
                if cost > remaining:
                    continue
                comparison_selected.append((chunk, block))
                citations[str(rank)] = self._citation(chunk, rank=rank)
                company_counts[company] += 1
                seen.add(identity)
                remaining -= cost
            if comparison_selected:
                context += (
                    "\n\nInternal database comparison evidence. A semantic peer candidate "
                    "is not a confirmed direct competitor. Keep its company and source separate "
                    "from the target deal.\n\n"
                    + "\n\n".join(block for _, block in comparison_selected)
                )
        for item in competitor_blocks:
            rank = len(citations) + 1
            context += (f"\n\nRetrieval block R{rank:03d} | Citation marker: [R{rank:03d}] | "
                        f"Document: {item['title']} | Location: {item['location']}\n{item['text']}")
            citations[str(rank)] = {'rank': rank, 'document_id': item['source_id'],
                'title': item['title'], 'url': self._safe_http_url(item['url']),
                'location': item['location'], 'locator': {}}
        source_counts = Counter(str(chunk.source_id) for chunk in selected)
        stats = {
            "strategy": strategy,
            "candidate_count": len(candidates),
            "selected_chunk_count": len(selected) + len(comparison_selected),
            "selected_document_count": len(source_counts),
            "selected_document_ids": list(source_counts),
            "supplemented_document_ids": supplemented_document_ids,
            "estimated_context_tokens": estimate_tokens(context),
            "context_budget_tokens": self.max_tokens + competitor_reserve,
            "context_budget_basis": "serialized_message",
            "formula_dependency_chunk_count": len(dependency_chunks),
            "formula_dependency_warnings": dependency_notes,
            "primary_financial_chunk_count": len(primary_selected),
            "pending_financial_chunks": pending_primary,
            "saved_competitor_block_count": len(competitor_blocks),
            "saved_competitor_context_tokens": competitor_reserve,
        }
        if comparison is not None:
            stats["our_deal_comparison"] = {
                "retrieval_scope": "global_indexed_deal_documents",
                "candidate_deal_count": comparison["candidate_deal_count"],
                "ranked_chunk_count": len(comparison["chunks"]),
                "selected_chunk_count": len(comparison_selected),
                "context_budget_tokens": comparison_budget,
                "estimated_context_tokens": sum(
                    estimate_tokens(block) + 2 for _, block in comparison_selected
                ),
                "selected_companies": sorted({
                    comparison["source_info"][str(chunk.source_id)]["company"]
                    for chunk, _ in comparison_selected
                }),
            }
        if financial_snapshot:
            stats['financial_snapshot_id'] = financial_snapshot['id']
            stats['financial_coverage'] = financial_snapshot['coverage']
            stats['financial_snapshot_reserve_tokens'] = original_budget - self.max_tokens
        self.max_tokens = original_budget
        self.section_stats[title] = stats
        return {"context": context, "metadata": stats, "citations": citations}

    @property
    def covered_document_ids(self) -> set[str]:
        covered: set[str] = set()
        for stats in self.section_stats.values():
            covered.update(stats.get("selected_document_ids") or [])
        return covered

    @property
    def total_selected_chunks(self) -> int:
        return sum(int(stats.get("selected_chunk_count") or 0) for stats in self.section_stats.values())
