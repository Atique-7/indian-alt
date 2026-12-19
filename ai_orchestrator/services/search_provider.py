import logging
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any
from urllib.parse import urlparse

import requests
from django.conf import settings
from django.core.cache import cache

logger = logging.getLogger(__name__)


class SearXNGProviderService:
    def __init__(self, *, audit_context: dict[str, Any] | None = None):
        self.base_url = getattr(settings, "SEARXNG_BASE_URL", "http://localhost:8081").rstrip("/")
        self.timeout = float(getattr(settings, "SEARXNG_TIMEOUT", 15) or 15)
        self.max_results = int(getattr(settings, "SEARXNG_MAX_RESULTS", 30) or 30)
        self.search_workers = int(getattr(settings, "SEARXNG_SEARCH_WORKERS", 4) or 4)
        self.engines = [
            str(engine).strip()
            for engine in getattr(settings, "SEARXNG_ENGINES", [])
            if str(engine).strip()
        ]
        self.language = str(getattr(settings, "SEARXNG_LANGUAGE", "en-IN") or "en-IN").strip()
        self.cache_ttl = max(0, int(getattr(settings, "SEARXNG_CACHE_TTL", 300) or 0))
        self.last_status = "not_run"
        self.audit_context = dict(audit_context or {})

    def set_audit_context(self, **context: Any) -> None:
        self.audit_context = {
            **self.audit_context,
            **{key: value for key, value in context.items() if value not in (None, "")},
        }

    @staticmethod
    def _bounded_search_context(context: dict[str, Any] | None) -> dict[str, str]:
        allowed = ("purpose", "company", "sector", "industry", "geography", "question")
        return {
            key: str((context or {}).get(key) or "")[:1000]
            for key in allowed
            if str((context or {}).get(key) or "").strip()
        }

    def _start_search_audit(
        self,
        *,
        query: str,
        engines: list[str | None],
        time_range: str | None,
        audit_context: dict[str, Any] | None,
    ):
        if not getattr(settings, "AI_WEB_SEARCH_AUDIT_ENABLED", True):
            return None, time.monotonic()
        try:
            from celery import current_task
            from ai_orchestrator.services.realtime import broadcast_audit_log_update
            from ai_orchestrator.services.runtime import AIRuntimeService

            context = {**self.audit_context, **(audit_context or {})}
            task_id = context.get("celery_task_id")
            if not task_id:
                task_id = getattr(getattr(current_task, "request", None), "id", None)
            parent_label = str(context.get("context_label") or "").strip()
            label = f"{parent_label}: Web search" if parent_label else "Web search"
            audit = AIRuntimeService.create_audit_log(
                source_type="web_search",
                source_id=str(context.get("source_id") or "") or None,
                context_label=f"{label}: {query}"[:500],
                status="PROCESSING",
                is_success=False,
                model_used="searxng",
                system_prompt="Public web search through the configured SearXNG service.",
                user_prompt=query,
                celery_task_id=str(task_id) if task_id else None,
                source_metadata={
                    "search_provider": "searxng",
                    "query": query,
                    "engines": [engine for engine in engines if engine],
                    "time_range": time_range,
                    "parent_audit_log_id": str(context.get("parent_audit_log_id") or "") or None,
                    "caller_source_type": context.get("source_type"),
                    "search_context": self._bounded_search_context(context.get("search_context")),
                },
            )
            audit.model_provider = "searxng"
            audit.save(update_fields=["model_provider"])
            broadcast_audit_log_update(audit, event_type="snapshot", done=False)
            return audit, time.monotonic()
        except Exception as exc:
            logger.warning("Could not create SearXNG audit row for %r: %s", query, exc)
            return None, time.monotonic()

    @staticmethod
    def _finish_search_audit(
        audit,
        started_at: float,
        *,
        query: str,
        status: str,
        results: list[dict[str, Any]],
        attempts: list[dict[str, Any]],
        cache_hit: bool = False,
        error: str = "",
    ) -> None:
        if audit is None:
            return
        try:
            from django.utils import timezone
            from ai_orchestrator.services.realtime import broadcast_audit_log_update

            public_results = [
                {
                    "title": str(item.get("title") or "")[:500],
                    "url": str(item.get("url") or "")[:2000],
                    "snippet": str(item.get("snippet") or "")[:4000],
                    "engine": str(item.get("engine") or "")[:100],
                    "engines": list(item.get("engines") or []),
                    "published_date": str(item.get("published_date") or "")[:100],
                    "query": str(item.get("query") or query)[:500],
                }
                for item in results
            ]
            payload = {
                "provider": "searxng",
                "query": query,
                "status": status,
                "cache_hit": cache_hit,
                "result_count": len(public_results),
                "attempts": attempts,
                "results": public_results,
            }
            audit.status = "FAILED" if status == "failed" else "COMPLETED"
            audit.is_success = status != "failed"
            audit.completed_at = timezone.now()
            audit.request_duration_ms = max(0, int((time.monotonic() - started_at) * 1000))
            audit.error_message = error[:2000] if error else ""
            audit.parsed_json = payload
            audit.raw_response = json.dumps(payload, ensure_ascii=False)
            audit.source_metadata = {
                **(audit.source_metadata or {}),
                "search_status": status,
                "search_result_count": len(public_results),
                "cache_hit": cache_hit,
                "attempts": attempts,
            }
            audit.save(update_fields=[
                "status", "is_success", "completed_at", "request_duration_ms",
                "error_message", "parsed_json", "raw_response", "source_metadata",
            ])
            broadcast_audit_log_update(audit, event_type="terminal", done=True)
        except Exception as exc:
            logger.warning("Could not finish SearXNG audit row for %r: %s", query, exc)

    def search_results(
        self, query: str, num_results: int = 5, *,
        context: dict | None = None,
        aggregate_engines: bool = False,
        engine_subset: list[str] | None = None,
        time_range: str | None = None,
        skip_intent_planning: bool = False,
    ) -> list[dict[str, Any]]:
        """Search one query, optionally using a trusted pre-planned query.

        ``skip_intent_planning`` is reserved for internal callers that already
        generated and validated the query with the model. It avoids a second
        planner request immediately before contacting SearXNG, which is
        important when the single inference worker is busy with another job.
        Browser/API callers continue through ``search_many`` and are always
        intent-planned.
        """
        if skip_intent_planning:
            if num_results <= 0:
                self.last_status = "no_results"
                return []
            results = self._search_results(
                query,
                num_results=num_results,
                aggregate_engines=aggregate_engines,
                engine_subset=engine_subset,
                time_range=time_range,
                audit_context={
                    **self.audit_context,
                    "search_context": context or {},
                },
            )
            return [
                result for result in results
                if not self._is_low_value_navigation_result(result)
            ][:num_results]
        return self.search_many(
            [query], results_per_query=num_results, max_results=num_results,
            context=context, time_range=time_range,
            engine_subset=engine_subset,
        )

    def _search_results(
        self,
        query: str,
        num_results: int = 5,
        *,
        aggregate_engines: bool = False,
        engine_subset: list[str] | None = None,
        time_range: str | None = None,
        audit_context: dict[str, Any] | None = None,
        outcome: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return normalized SearXNG results, keeping source metadata for grounding."""
        def record_status(status: str) -> None:
            if outcome is None:
                self.last_status = status
            else:
                outcome["status"] = status

        query = self.sanitize_query(query)
        if not query:
            record_status("no_results")
            return []
        raw_results: list[dict[str, Any]] = []
        record_status("searching")
        had_error = False
        selected_engines = engine_subset if engine_subset is not None else self.engines
        engine_order = (
            [",".join(selected_engines) if selected_engines else None]
            if aggregate_engines
            else self._engine_order(query)
        )
        search_audit, audit_started_at = self._start_search_audit(
            query=query,
            engines=engine_order,
            time_range=time_range,
            audit_context=audit_context,
        )
        attempts: list[dict[str, Any]] = []
        cache_key = self._cache_key(query, num_results, engine_order) + f":{time_range or 'all'}"
        if self.cache_ttl:
            try:
                cached = cache.get(cache_key)
            except Exception:
                cached = None
            if isinstance(cached, list):
                record_status("cache_hit")
                record_web_search_telemetry(query, selected_engines, len(cached), is_cache_hit=True)
                self._finish_search_audit(
                    search_audit, audit_started_at, query=query, status="cache_hit",
                    results=cached, attempts=attempts, cache_hit=True,
                )
                return cached
        for engine in engine_order:
            params = {"q": query, "format": "json", "language": self.language}
            if time_range in {"day", "month", "year"}:
                params["time_range"] = time_range
            if engine:
                params["engines"] = engine
            try:
                logger.info("Querying SearXNG at %s with engine %s for: %s", self.base_url, engine or "default", query)
                response = requests.get(
                    f"{self.base_url}/search",
                    params=params,
                    headers={
                        "X-Real-IP": "127.0.0.1",
                        "X-Forwarded-For": "127.0.0.1",
                    },
                    timeout=self.timeout,
                )
                response.raise_for_status()
                payload = response.json() or {}
                raw_results = payload.get("results", [])[: max(0, num_results)]
                attempts.append({
                    "engine": engine or "default",
                    "status_code": response.status_code,
                    "result_count": len(raw_results),
                    "fallback_without_time_range": False,
                })
                if raw_results:
                    break
                engine_errors = payload.get("unresponsive_engines") or []
                had_error |= bool(engine_errors)
                logger.warning(
                    "SearXNG engine %s returned no results for %r%s",
                    engine or "default",
                    query,
                    f": {engine_errors}" if engine_errors else "",
                )
            except Exception as exc:
                had_error = True
                attempts.append({
                    "engine": engine or "default",
                    "error": str(exc)[:500],
                    "fallback_without_time_range": False,
                })
                logger.warning("SearXNG engine %s failed for %r: %s", engine or "default", query, exc)

        # Fallback: if time-bounded search yielded 0 results, retry without time constraint
        if not raw_results and time_range in {"day", "month", "year"}:
            logger.info("Time-range %r yielded no results for %r; retrying without time constraint.", time_range, query)
            for engine in engine_order:
                params = {"q": query, "format": "json", "language": self.language}
                if engine:
                    params["engines"] = engine
                try:
                    logger.info("Querying SearXNG at %s (fallback without time_range) with engine %s for: %s", self.base_url, engine or "default", query)
                    response = requests.get(
                        f"{self.base_url}/search",
                        params=params,
                        headers={
                            "X-Real-IP": "127.0.0.1",
                            "X-Forwarded-For": "127.0.0.1",
                        },
                        timeout=self.timeout,
                    )
                    response.raise_for_status()
                    payload = response.json() or {}
                    raw_results = payload.get("results", [])[: max(0, num_results)]
                    attempts.append({
                        "engine": engine or "default",
                        "status_code": response.status_code,
                        "result_count": len(raw_results),
                        "fallback_without_time_range": True,
                    })
                    if raw_results:
                        break
                except Exception as exc:
                    had_error = True
                    attempts.append({
                        "engine": engine or "default",
                        "error": str(exc)[:500],
                        "fallback_without_time_range": True,
                    })
                    logger.warning("SearXNG fallback engine %s failed for %r: %s", engine or "default", query, exc)

        results: list[dict[str, Any]] = []
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or "").strip()
            title = str(item.get("title") or "").strip()
            snippet = str(item.get("content") or "").strip()
            if not url or not (title or snippet):
                continue
            results.append({
                "title": title,
                "snippet": snippet,
                "url": url,
                "engine": str(item.get("engine") or "").strip(),
                "engines": [str(engine).strip() for engine in (item.get("engines") or []) if str(engine).strip()],
                "published_date": str(item.get("publishedDate") or item.get("pubdate") or "").strip(),
                "query": query,
                "score": item.get("score"),
            })
        search_status = "completed" if results else ("failed" if had_error else "no_results")
        record_status(search_status)
        if results and self.cache_ttl:
            try:
                cache.set(cache_key, results, timeout=self.cache_ttl)
            except Exception:
                pass
        record_web_search_telemetry(query, selected_engines, len(results), is_cache_hit=False)
        audit_error = "; ".join(
            str(attempt.get("error") or "") for attempt in attempts if attempt.get("error")
        )
        self._finish_search_audit(
            search_audit,
            audit_started_at,
            query=query,
            status=search_status,
            results=results,
            attempts=attempts,
            error=audit_error,
        )
        return results

    def _cache_key(self, query: str, num_results: int, engine_order: list[str | None]) -> str:
        material = "|".join([
            self.base_url,
            self.language,
            str(num_results),
            ",".join(str(engine or "default") for engine in engine_order),
            query.casefold(),
        ])
        return f"searxng:search:{hashlib.sha256(material.encode('utf-8')).hexdigest()}"

    @staticmethod
    def sanitize_query(value: Any, *, max_length: int = 320) -> str:
        """Bound outbound queries and remove common accidental private identifiers."""
        query = re.sub(r"[\x00-\x1f\x7f]+", " ", str(value or ""))
        query = re.sub(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", " ", query, flags=re.IGNORECASE)
        query = re.sub(r"(?<!\d)(?:\+?\d[\d ()-]{8,}\d)(?!\d)", " ", query)
        query = re.sub(
            r"(?i)(?:\b(?:INR|USD|EUR|GBP|Rs\.?)\s*[₹$€£]?|[₹$€£])\s*\d[\d,.]*\s*(?:crore|cr|lakh|million|billion|mn|bn)?\b",
            " ",
            query,
        )
        query = re.sub(r"(?<!\w)\d+(?:\.\d+)?%(?!\w)", " ", query)
        return re.sub(r"\s+", " ", query).strip()[:max_length]

    def _engine_order(self, query: str) -> list[str | None]:
        """Distribute queries across engines, retaining sequential fallbacks."""
        if not self.engines:
            return [None]
        digest = hashlib.sha256(query.strip().casefold().encode("utf-8")).digest()
        start = int.from_bytes(digest[:4], "big") % len(self.engines)
        return self.engines[start:] + self.engines[:start]

    def engine_subset_for_query(self, query: str, *, limit: int = 3) -> list[str]:
        """Choose a small provider group suited to one planned query."""
        lowered = str(query or "").casefold()
        if re.search(r"\b(news|latest|recent|today|update|funding|investment|acquisition|regulatory|regulation|licen[cs]e|rbi)\b", lowered):
            anchors = ["brave", "duckduckgo news", "bing news"]
            optional = ["brave.news", "duckduckgo web", "mwmbl"]
        elif re.search(r"\b(what is|who is|overview|profile|founded|founder|headquarter|business model|history)\b", lowered):
            anchors = ["brave", "duckduckgo web", "bing"]
            optional = ["wikipedia", "wikidata", "mwmbl"]
        else:
            anchors = ["brave", "duckduckgo web", "bing"]
            optional = ["mwmbl", "privacywall", "wikipedia"]

        configured = {engine.casefold(): engine for engine in self.engines}
        selected = [configured[name.casefold()] for name in anchors if name.casefold() in configured]
        available_optional = [configured[name.casefold()] for name in optional if name.casefold() in configured]
        if available_optional and len(selected) < limit:
            digest = hashlib.sha256(str(query or "").strip().casefold().encode("utf-8")).digest()
            start = int.from_bytes(digest[:4], "big") % len(available_optional)
            selected.extend((available_optional[start:] + available_optional[:start])[: limit - len(selected)])
        available = [*selected, *[engine for engine in self.engines if engine not in selected]]
        if not available:
            return []
        return available[:limit]

    def _engine_subset(self, query: str, *, limit: int = 3) -> list[str]:
        """Backward-compatible alias for callers outside the shared provider."""
        return self.engine_subset_for_query(query, limit=limit)

    def search_many(
        self,
        queries: list[str],
        *,
        results_per_query: int = 5,
        max_results: int | None = None,
        plan_queries: bool = True,
        context: dict | None = None,
        time_range: str | None = None,
        engine_subset: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Infer queries, retrieve concurrently, and deduplicate source URLs.

        The legacy plan_queries argument is retained for callers, but can no
        longer disable inference. Disabled or failed planning blocks retrieval.
        """
        unique_queries = list(dict.fromkeys(query.strip() for query in queries if query and query.strip()))
        plan = {"source": "provided", "queries": unique_queries, "time_range": None}
        self.last_plan = plan
        if unique_queries:
            from .search_query_planner import SearchQueryPlanner
            plan = SearchQueryPlanner().plan(unique_queries, self.sanitize_query, context=context)
            self.last_plan = plan
            if plan.get("source") != "vm":
                self.last_status = "planning_failed"
                logger.warning("Public search blocked: intent planning %s", self.last_plan.get("source"))
                return []
            unique_queries = plan["queries"]
        if (max_results is not None and max_results <= 0) or results_per_query <= 0:
            self.last_status = "no_results"
            return []
        if not unique_queries:
            self.last_status = "no_results"
            return []

        results_by_query: dict[str, list[dict[str, Any]]] = {}
        outcomes = {query: {} for query in unique_queries}
        worker_count = max(1, min(self.search_workers, len(unique_queries)))
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            future_queries = {
                executor.submit(
                    self._search_results,
                    query,
                    results_per_query,
                    aggregate_engines=True,
                    engine_subset=engine_subset if engine_subset is not None else self.engine_subset_for_query(query),
                    time_range=time_range or plan.get("time_range"),
                    outcome=outcomes[query],
                    audit_context={
                        **self.audit_context,
                        "search_context": context or {},
                    },
                ): query
                for query in unique_queries
            }
            for future in as_completed(future_queries):
                query = future_queries[future]
                try:
                    results_by_query[query] = future.result()
                except Exception as exc:
                    logger.warning("SearXNG query failed for %r: %s", query, exc)
                    results_by_query[query] = []
                    outcomes[query]["status"] = "failed"

        failed_count = sum(outcome.get("status") == "failed" for outcome in outcomes.values())
        combined: list[dict[str, Any]] = []
        seen_urls: set[str] = set()
        result_limit = max_results if max_results is not None else self.max_results
        result_groups = [results_by_query.get(query, []) for query in unique_queries]
        max_group_size = max((len(group) for group in result_groups), default=0)
        for result_index in range(max_group_size):
            for group in result_groups:
                if result_index >= len(group):
                    continue
                result = group[result_index]
                if self._is_low_value_navigation_result(result):
                    continue
                key = self.normalize_url(result.get("url"))
                if not key or key in seen_urls:
                    continue
                seen_urls.add(key)
                combined.append(result)
                if len(combined) >= result_limit:
                    self.last_status = "partial" if failed_count else "completed"
                    return combined
        if failed_count:
            self.last_status = "failed" if failed_count == len(unique_queries) else "partial"
        else:
            self.last_status = "completed" if combined else "no_results"
        return combined

    @staticmethod
    def _is_low_value_navigation_result(result: dict[str, Any]) -> bool:
        """Exclude account/navigation pages that do not provide research evidence."""
        haystack = f"{result.get('title') or ''} {result.get('url') or ''}".casefold()
        if re.search(r"(?:\bsign[ -]?up\b|\blog[ -]?in\b|\bdashboard\b|\bonboarding\b|/login(?:[/?#]|$)|/signup(?:[/?#]|$))", haystack):
            return True

        query = str(result.get("query") or "").casefold()
        research_terms = r"\b(news|latest|recent|development|regulatory|regulation|funding|investment|valuation|competitor|market|risk|lawsuit|acquisition)\b"
        if not re.search(research_terms, query):
            return False
        parsed = urlparse(str(result.get("url") or ""))
        path = parsed.path.rstrip("/")
        title = str(result.get("title") or "").casefold()
        return not path or bool(re.search(r"\b(payment solution|payment gateway|customer care|support)\b", title))

    def format_context(
        self,
        results: list[dict[str, Any]],
        *,
        heading: str = "Real-Time Web Search Evidence",
        include_query: bool = True,
        include_page_content: bool = False,
    ) -> str:
        if not results:
            if self.last_status == "planning_failed":
                return "Web search was not performed because intent inference was unavailable or invalid. Do not claim public sources were checked."
            if self.last_status in {"failed", "partial"}:
                return "The web search provider could not complete the request. No public evidence was retrieved."
            return "Web search returned no relevant results."
        lines = [f"### {heading} ###"]
        if self.last_status == "partial":
            lines.append("Some public searches failed. Treat the retrieved evidence as incomplete.")
        for index, result in enumerate(results, 1):
            item_lines = [
                f"[S{index}] {result.get('title') or 'Untitled result'}",
                f"Snippet: {result.get('snippet') or 'No snippet available'}",
            ]
            if include_page_content and result.get("page_content"):
                item_lines.append(f"Page excerpt: {result.get('page_content')}")
            item_lines.extend([f"URL: {result.get('url')}", ""])
            if include_query:
                item_lines.insert(1, f"Query: {result.get('query') or 'N/A'}")
            lines.extend(item_lines)
        return "\n".join(lines).strip()

    def search(self, query: str, num_results: int = 5) -> str:
        """Backward-compatible formatted search context for existing callers."""
        return self.format_context(self.search_results(query, num_results))

    @staticmethod
    def normalize_url(value: Any) -> str:
        return str(value or "").strip().rstrip("/").casefold()


def record_web_search_telemetry(
    query: str,
    engines: list[str] | str | None,
    results_count: int,
    *,
    is_cache_hit: bool = False,
) -> None:
    try:
        import sys
        if "test" in sys.argv:
            return

        import json
        from django.utils import timezone
        from ai_orchestrator.models import AISystemSetting

        today_str = timezone.localdate().isoformat()
        now_iso = timezone.now().isoformat()

        # Total count
        total_setting, _ = AISystemSetting.objects.get_or_create(
            key="WEB_SEARCH_TOTAL_COUNT",
            defaults={"value": "0", "description": "Total number of web search queries executed"},
        )
        try:
            current_total = int(total_setting.value)
        except (ValueError, TypeError):
            current_total = 0
        total_setting.value = str(current_total + 1)
        total_setting.save(update_fields=["value", "updated_at"])

        # Daily counts
        daily_setting, _ = AISystemSetting.objects.get_or_create(
            key="WEB_SEARCH_DAILY_COUNTS",
            defaults={"value": "{}", "description": "Daily web search query counts as JSON"},
        )
        try:
            daily_data = json.loads(daily_setting.value)
        except Exception:
            daily_data = {}
        daily_data[today_str] = daily_data.get(today_str, 0) + 1
        if len(daily_data) > 30:
            sorted_days = sorted(daily_data.keys())
            daily_data = {d: daily_data[d] for d in sorted_days[-30:]}
        daily_setting.value = json.dumps(daily_data)
        daily_setting.save(update_fields=["value", "updated_at"])

        # Recent queries list (keep last 30)
        recent_setting, _ = AISystemSetting.objects.get_or_create(
            key="WEB_SEARCH_RECENT_QUERIES",
            defaults={"value": "[]", "description": "Recent web search queries as JSON list"},
        )
        try:
            recent_list = json.loads(recent_setting.value)
        except Exception:
            recent_list = []

        engine_str = ", ".join(engines) if isinstance(engines, list) else str(engines or "default")
        recent_list.insert(0, {
            "timestamp": now_iso,
            "query": query[:250],
            "engines": engine_str,
            "results_count": results_count,
            "cache_hit": is_cache_hit,
        })
        recent_setting.value = json.dumps(recent_list[:30])
        recent_setting.save(update_fields=["value", "updated_at"])
    except Exception as exc:
        logger.warning("Failed to record web search telemetry: %s", exc)


def get_web_search_telemetry() -> dict[str, Any]:
    try:
        import json
        from django.utils import timezone
        from ai_orchestrator.models import AISystemSetting

        today_str = timezone.localdate().isoformat()

        total_setting = AISystemSetting.objects.filter(key="WEB_SEARCH_TOTAL_COUNT").first()
        try:
            total_queries = int(total_setting.value) if total_setting else 0
        except (ValueError, TypeError):
            total_queries = 0

        daily_setting = AISystemSetting.objects.filter(key="WEB_SEARCH_DAILY_COUNTS").first()
        try:
            daily_counts = json.loads(daily_setting.value) if daily_setting else {}
        except Exception:
            daily_counts = {}
        today_queries = daily_counts.get(today_str, 0)

        recent_setting = AISystemSetting.objects.filter(key="WEB_SEARCH_RECENT_QUERIES").first()
        try:
            recent_queries = json.loads(recent_setting.value) if recent_setting else []
        except Exception:
            recent_queries = []

        return {
            "total_queries": total_queries,
            "today_queries": today_queries,
            "daily_counts": daily_counts,
            "recent_queries": recent_queries,
        }
    except Exception as exc:
        logger.warning("Failed to retrieve web search telemetry: %s", exc)
        return {
            "total_queries": 0,
            "today_queries": 0,
            "daily_counts": {},
            "recent_queries": [],
        }
