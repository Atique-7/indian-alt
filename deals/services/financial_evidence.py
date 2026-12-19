"""Resolve extracted metrics against primary statement cells, years and units."""
import re
from decimal import Decimal, InvalidOperation
from deals.services.financial_units import amount_units
from deals.services.ledger_financials import fiscal_period, number

CONTRACT = 'primary-financial-fields-v2'
ALIASES = {
    'revenue': {'revenue', 'revenues', 'operatingrevenue', 'netsales', 'revenuefromoperations'},
    'cogs': {'cogs', 'costofgoodssold', 'costofmaterials', 'purchasesofservices'},
    'gross_profit': {'grossprofit', 'grossmargin'},
    'gross_margin': {'grossmargin', 'gm', 'grossprofitmargin'},
    'ebitda_margin': {'ebitda', 'ebitdamargin', 'adjustedebitda'},
    'pat': {'pat', 'netprofit', 'profitaftertax'},
    'pat_margin': {'pat', 'patmargin', 'netprofitmargin'},
    'profit_before_tax': {'pbt', 'profitbeforetax'},
    'tax': {'tax', 'taxexpense', 'incometax', 'incometaxexpense'},
    'interest': {'interest', 'financecosts', 'interestexpense'},
    'expenses': {'expenses', 'totalexpenses', 'operatingexpenses', 'otherexpenses'},
    'revenue_growth': {'yoy', 'yoygrowth', 'revenuegrowth', 'salesgrowth'},
}

def clean(text):
    return re.sub(r'[^a-z0-9]', '', str(text).casefold())

def reported_unit(text):
    currencies, scales = amount_units(str(text))
    if len(currencies) != 1 or len(scales) > 1:
        return None
    return " ".join([*currencies, *scales])


def period_key(text):
    period = fiscal_period(text)
    if period:
        return period[:2]
    if re.fullmatch(r'20\d{2}-03-31(?: 00:00:00)?', str(text)):
        return fiscal_period(str(text)[:4])[:2]


def supported_sentence(key, amount, period, value, evidence):
    """Accept a single unambiguous statement. Multi-column tables need cell evidence."""
    for line in re.split(r'[\n;]|(?<=\.)\s+', evidence):
        line = re.sub(r'^R\d{3}\s+', '', line.strip())
        match = re.fullmatch(
            r'([a-z ]+?)\s*(?:was|is|of|:|=)?\s*'
            r'((?:(?:INR|USD|EUR|GBP|Rs\.?|₹)\s*)?-?\d[\d,]*(?:\.\d+)?'
            r'\s*(?:crores?|cr|lakhs?|mn|millions?|thousands?|%)?)'
            r'\s+(?:(?:in|for)\s+)?(FY\s*\d{2,4}[AEFP]?)\.?', line, re.I)
        if not match or clean(match[1]) not in ALIASES.get(key, {clean(key)}):
            continue
        if period_key(match[3]) != period or number(match[2]) != amount:
            continue
        if '%' in match[2] and '%' in str(value):
            return f'{amount}%'
        unit = reported_unit(match[2])
        if unit and '%' not in str(value):
            return str(value).strip() if reported_unit(str(value)) == unit else f'{amount} {unit}'


def resolve_metric(key, value, fy, refs, citations, evidence_by_ref):
    """Return a source-native value and verified refs; never guess a scale."""
    amount = number(value)
    period = period_key(fy)
    ratios = {"gross_margin", "ebitda_margin", "pat_margin", "revenue_growth", "tax_rate",
              "dividend_payout", "contribution_margin", "roce", "roe", "roic"}
    if (key in ratios) != ("%" in str(value)):
        return None, []
    if not period or amount is None:
        return None, []
    verified = []
    resolved = []
    for ref in refs:
        source = citations.get(ref)
        if not source:
            # Empty citation metadata is valid only with a real source excerpt.
            if ref not in citations or not evidence_by_ref.get(ref):
                continue
            source = {}
        if source.get("source_hash") and source.get("current_source_hash") and source["source_hash"] != source["current_source_hash"]:
            continue
        if (source.get('locator') or {}).get('kind') == 'reviewed_key_financials':
            continue
        cells = source.get('financial_cells') or {}
        if cells or source.get('visible_cells'):
            for address, fact in cells.items():
                if "visible_cells" in source and address not in (source["visible_cells"] or []):
                    continue
                if fact.get("state", "supported") != "supported" or fact.get("provenance") in {"ocr", "unverified"}:
                    continue
                if fact.get("document_id") and str(fact["document_id"]) != str(source.get("document_id")):
                    continue
                if fact.get("source_hash") and fact["source_hash"] != source.get("source_hash"):
                    continue
                if fact.get('period_scope', 'annual') != 'annual':
                    continue
                if period_key(fact.get('period')) != period:
                    continue
                resolved_period = fact.get('resolved_period') or {}
                if resolved_period.get('scope', 'annual') != 'annual':
                    continue
                if resolved_period.get('year', period[0] % 100) != period[0] % 100:
                    continue
                status = resolved_period.get('status')
                if status not in {None, 'actual', 'forecast', 'unknown'} or (status in {'actual', 'forecast'} and (status == 'forecast') != period[1]):
                    continue
                aliases = ALIASES.get(key, {clean(key)})
                if clean(fact.get('row_label')) not in aliases:
                    continue
                percent = '%' in fact.get('number_format', '')
                if percent != ('%' in str(value)):
                    continue
                try:
                    raw = Decimal(str(fact.get('value')))
                except InvalidOperation:
                    continue
                if not raw.is_finite() or raw * (100 if percent else 1) != amount:
                    continue
                raw = amount
                labels = fact.get("unit_labels") or []
                unit = "%" if percent else reported_unit(" ".join(map(str, labels)))
                if not unit:
                    continue
                native = format(raw, 'f').rstrip('0').rstrip('.') if '.' in format(raw, 'f') else str(raw)
                resolved.append(native + (unit if percent else ' '+unit if unit else ''))
                verified.append(ref)
        else:
            evidence = evidence_by_ref.get(ref, '')
            # Model-generated summaries can contain guessed units and periods.
            locator = source.get('locator') or {}
            if locator.get('kind') in {'metric', 'table_summary', 'claim'} or re.search(r'"(?:key_highlights|confidence)"\s*:', evidence):
                continue
            supported = supported_sentence(key, amount, period, value, evidence)
            if supported:
                resolved.append(supported)
                verified.append(ref)
    if not verified or len(set(map(str, resolved))) != 1:
        return None, []
    return resolved[0], list(dict.fromkeys(verified))
