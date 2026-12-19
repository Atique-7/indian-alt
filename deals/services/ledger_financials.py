"""One consistent fiscal-period snapshot for the deal ledger."""
import re
from decimal import Decimal, InvalidOperation
from django.utils import timezone
from .financial_units import amount_units, SCALE_PATTERNS


def fiscal_period(value):
    text = str(value or '').strip().upper()
    match = re.fullmatch(r'(?:FY\s*)?(20\d{2}|\d{2})(?:[-/](20\d{2}|\d{2}))?\s*(A|E|F|P|ACTUAL|ACTUALS|ESTIMATE|FORECAST|PROJECTED)?', text)
    if not match:
        return None
    if match[2] and int(match[2]) % 100 != (int(match[1]) + 1) % 100:
        return None
    year = int(match[2] or match[1])
    year = year + 2000 if year < 100 else year
    forecast = match[3] in {'E', 'F', 'P', 'ESTIMATE', 'FORECAST', 'PROJECTED'}
    today = timezone.localdate()
    last_closed_year = today.year if today.month >= 4 else today.year - 1
    forecast = forecast or year > last_closed_year
    return year, forecast, f'FY{year % 100:02d}' + ('E' if forecast else '')


def number(value):
    text = str(value if value is not None else '').strip().replace(',', '').replace('−', '-')
    # Accounting exports often put the currency outside the parentheses.
    text = re.sub(r'\(\s*(\d+(?:\.\d+)?)\s*%?\s*\)', r'-\1', text)
    if text.startswith('(') and text.endswith(')'):
        text = '-' + text[1:-1]
    matches = re.findall(r'-?(?:\d+(?:\.\d+)?|\.\d+)', text)
    if len(matches) != 1:
        return None
    try:
        result = Decimal(matches[0])
        return result if result.is_finite() else None
    except InvalidOperation:
        return None


def crore_amount(value, statement):
    if '%' in str(value):
        return None
    amount = number(value)
    if amount is None:
        return None
    data = statement.data or {}
    unit_text = f"{value} {data.get('currency', '')} {data.get('unit', data.get('units', ''))}".lower()
    currencies, scales = amount_units(unit_text)
    if currencies - {"INR"} or len(scales) > 1:
        return None
    if scales:
        scale = next(iter(scales))
        if not currencies and scale not in {"Cr", "lakh"}:
            return None
        return amount * SCALE_PATTERNS[scale][0] / Decimal(10000000)
    if currencies:
        return amount / Decimal(10000000)
    # The existing VI adapter and financial UI use INR crore for bare amounts.
    provenance = ((statement.provenance or {}).get('metrics') or {}).get('revenue') or {}
    if statement.data_source == 'venture_intelligence' and provenance.get('source') != 'local_ai':
        return amount
    return None


def render(value):
    if value is None:
        return None
    return format(value.quantize(Decimal('.01')), 'f').rstrip('0').rstrip('.')


def snapshot(statements):
    from copy import copy
    filtered = []
    for statement in statements:
        row = copy(statement)
        metrics = (statement.provenance or {}).get('metrics') or {}
        row.data = {}
        for key, value in (statement.data or {}).items():
            info = metrics.get(key) or {}
            if info.get('status') and info['status'] not in {'supported', 'derived'}:
                continue
            sources = info.get('sources') or []
            if sources and all((source.get('locator') or {}).get('kind') == 'reviewed_key_financials'
                               or source.get('title') == 'Accepted Key Financials' for source in sources):
                continue
            row.data[key] = value
        if row.data.keys() - {'fy', 'fin_type', 'currency', 'unit', 'units'}:
            filtered.append(row)
    statements = filtered
    # Once the target has a refreshed, primary-verified extraction, stale AI
    # rows from previous runs must not supply competing years or metrics.
    contract = 'primary-financial-fields-v2'
    has_verified = any(any(p.get('extraction_contract') == contract for p in ((s.provenance or {}).get('metrics') or {}).values()) for s in statements)
    if has_verified:
        filtered = []
        for statement in statements:
            source = (statement.provenance or {}).get('metrics') or {}
            row = copy(statement)
            row.data = {key: value for key, value in (statement.data or {}).items()
                        if statement.data_source == 'venture_intelligence' and source.get(key, {}).get('source') != 'local_ai'
                        or source.get(key, {}).get('extraction_contract') == contract}
            if row.data:
                filtered.append(row)
        statements = filtered
    rows = [s for s in statements if s.statement_type == 'profit_loss' and fiscal_period(s.fy)]
    if not rows:
        return None
    # Prefer actual data over forecasts and consolidated over standalone for
    # the same year. Never blend periods or scopes to fill missing metrics.
    rows.sort(key=lambda s: (not fiscal_period(s.fy)[1], fiscal_period(s.fy)[0], s.fin_type == 'Consolidated',
                            str(getattr(s, 'updated_at', '') or getattr(s, 'created_at', ''))), reverse=True)
    latest = rows[0]
    year, forecast, label = fiscal_period(latest.fy)
    data = latest.data or {}

    def metric(keys):
        return next((data[k] for k in keys if data.get(k) is not None and data.get(k) != ''), None)

    revenue = crore_amount(metric(['revenue', 'operating_revenue', 'operating_income', 'operational_income', 'net_sales']), latest)
    growth = number(metric(['revenue_growth', 'yoy_growth', 'sales_growth']))
    prior = next((s for s in rows if fiscal_period(s.fy)[:2] == (year - 1, False) and s.fin_type == latest.fin_type), None)
    if growth is None and not forecast and prior and revenue is not None:
        previous = crore_amount(next((prior.data[k] for k in ['revenue', 'operating_revenue', 'operating_income', 'operational_income', 'net_sales'] if prior.data.get(k) is not None), None), prior)
        if previous is not None and previous > 0:
            growth = (revenue / previous - 1) * 100
    gross_margin = number(metric(['gross_margin', 'gross_profit_margin']))
    ebitda_margin = number(metric(['ebitda_margin', 'ebitda_percent']))
    if revenue is not None and revenue > 0:
        if gross_margin is None:
            gross_profit = crore_amount(metric(['gross_profit']), latest)
            if gross_profit is not None:
                gross_margin = gross_profit / revenue * 100
        if ebitda_margin is None:
            ebitda = crore_amount(metric(['ebitda']), latest)
            if ebitda is not None:
                ebitda_margin = ebitda / revenue * 100
    balance = next((s for s in statements if s.statement_type == 'balance_sheet' and fiscal_period(s.fy) and fiscal_period(s.fy)[:2] == (year, forecast) and s.fin_type == latest.fin_type), None)
    wc = number(metric(['working_capital_days', 'wc_days']))
    if wc is None and balance:
        wc = number((balance.data or {}).get('working_capital_days'))
    return {'fy': label, 'revenue_cr': render(revenue), 'yoy_growth_pct': render(growth),
            'gross_margin_pct': render(gross_margin), 'ebitda_margin_pct': render(ebitda_margin),
            'working_capital_days': render(wc), 'fin_type': latest.fin_type,
            'is_forecast': forecast, 'statement_id': str(latest.id)}


def for_deal(deal):
    relations = getattr(deal, 'ledger_target_relations', None)
    if relations is None:
        relations = deal.vi_relations.filter(relation_type='target').select_related('company_profile').prefetch_related('company_profile__financial_statements')
    # Compare whole snapshots so prior-year and balance-sheet data stay
    # within the same company profile even when several targets are linked.
    candidates = []
    for relation in relations:
        result = snapshot(list(relation.company_profile.financial_statements.all()))
        if result:
            result['company_name'] = getattr(relation.company_profile, 'name', '')
            candidates.append(result)
    return max(candidates, key=lambda item: (
        not item['is_forecast'], fiscal_period(item['fy'])[0],
        item['fin_type'] == 'Consolidated', item['revenue_cr'] is not None,
    ), default=None)
