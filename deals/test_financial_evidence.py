from django.test import SimpleTestCase
from deals.services.financial_evidence import resolve_metric

class FinancialEvidenceTests(SimpleTestCase):
    def test_monthly_values_cannot_fill_annual_ledger_fields(self):
        source={'R001':{'financial_cells':{'E10':{'value':100,'period':'FY25','period_scope':'monthly',
            'row_label':'Total Income','unit_labels':['INR Mn'],'number_format':''}}}}
        self.assertEqual(resolve_metric('revenue','100 INR Mn','FY25',['R001'],source,{}),(None,[]))

    def test_primary_worksheet_units_override_generated_crore_guess(self):
        sources = {'R001': {'financial_cells': {'H53': {'value': 41.274181703511154,
                    'period': '2026-03-31 00:00:00', 'row_label': 'PBT', 'unit_labels': ['Currency: INR Mn'], 'number_format': '#,##0'}}}}
        value, refs = resolve_metric('profit_before_tax', '41.274181703511154 INR Cr', 'FY26', ['R001'], sources, {})
        self.assertEqual(value, '41.274181703511154 INR Mn')
        self.assertEqual(refs, ['R001'])
        self.assertEqual(resolve_metric('profit_before_tax', value, 'FY25', ['R001'], sources, {}), (None, []))

    def test_percentage_uses_saved_fraction_and_matching_source_period(self):
        sources = {'R001': {'financial_cells': {'H46': {'value': .0813, 'period': 'FY26',
                    'row_label': 'EBITDA%', 'unit_labels': ['INR Mn'], 'number_format': '0.00%'}}}}
        self.assertEqual(resolve_metric('ebitda_margin', '8.13%', 'FY26', ['R001'], sources, {}), ('8.13%', ['R001']))

    def test_generated_implied_unit_summary_is_not_primary_financial_evidence(self):
        self.assertEqual(resolve_metric('ebitda', '82.62 INR Cr', 'FY22', ['R001'],
            {'R001': {'locator': {'kind': 'metric'}}}, {'R001': '82.62 INR Cr (implied by scale)'}), (None, []))

    def test_prose_requires_metric_period_and_amount_together(self):
        evidence = {'R001': 'R001 Revenue was INR 12 crore in FY24. PAT was INR 3 crore in FY25.'}
        for key, fy, amount in [('pat','FY24','12'), ('revenue','FY25','12'), ('revenue','FY24','3')]:
            self.assertEqual(resolve_metric(key, amount, fy, ['R001'], {'R001': {}}, evidence), (None, []))
        self.assertEqual(resolve_metric('revenue', '12', 'FY24', ['R001'], {'R001': {}}, evidence),
                         ('12 INR Cr', ['R001']))

    def test_cell_requires_exact_value_period_and_scale(self):
        fact = dict(value='12', period='FY24', row_label='PAT', unit_labels=['INR Mn'])
        for change in [dict(value='12.001'), dict(period='FY24E'), dict(period_scope='quarterly'),
                       dict(value=None), dict(unit_labels=['INR Mn', 'INR Cr'])]:
            source = {'R001': {'financial_cells': {'A1': {**fact, **change}}}}
            self.assertEqual(resolve_metric('pat', '12', 'FY24', ['R001'], source, {}), (None, []))

    def test_mixed_docling_page_keeps_headers_and_cell_origin(self):
        from types import SimpleNamespace
        from deals.services.financial_snapshot import extract_document_tables
        meta = dict(table_index=0, header_rows=[0, 1], currency='INR', unit='crore',
                    cells={'2,1': dict(provenance='native_text', source_bbox=[1,2,3,4]),
                           '2,2': dict(provenance='ocr')})
        page = dict(page=7, status='complete', provenance='native_text', table_metadata=[meta],
                    tables=[[['Metric','Actual','Forecast'],['','FY24','FY25'],['Revenue','0','23']]])
        doc = SimpleNamespace(id=1, title='Report', extraction_manifest=dict(extraction_engine='docling', pages=[page]))
        first, second = extract_document_tables(doc)['facts']
        self.assertEqual((first['value'], first['period']['status'], first['state']), ('0','actual','supported'))
        self.assertEqual(first['source_bbox'], [1,2,3,4])
        self.assertEqual((second['period']['status'], second['state']), ('forecast','ocr_unverified'))

    def test_source_identity_and_dimensions_survive_annual_header(self):
        fact = dict(value='7', period='FY24', row_label='EBITDA', unit_labels=['INR Mn'])
        for change, value in [(dict(row_label='Contribution margin 1'), '7'),
                              (dict(resolved_period={'scope': 'monthly'}), '7'),
                              (dict(resolved_period={'year': 23}), '7'),
                              (dict(number_format='0%'), '700%')]:
            with self.subTest(change=change):
                sources = {'R001': {'financial_cells': {'E19': {**fact, **change}}}}
                self.assertEqual(resolve_metric('ebitda', value, 'FY24', ['R001'], sources, {}), (None, []))

    def test_month_end_under_quarter_does_not_supply_a_quarter_total(self):
        from deals.services.financial_snapshot import period_from_headers
        period = period_from_headers(['FY24', 'Q1FY24', '2023-04-30'])
        self.assertEqual(period['scope'], 'monthly')

    def test_conflicting_units_stale_and_nonvisible_evidence_are_rejected(self):
        fact = dict(value=12, period="FY25", row_label="PAT", unit_labels=["INR Mn"])
        source = {"document_id": "a", "source_hash": "v1", "visible_cells": ["B5"]}
        for change, cell in [
            ({"current_source_hash": "v2"}, {}),
            ({"visible_cells": ["C5"]}, {}),
            ({}, {"source_hash": "v2"}), ({}, {"document_id": "b"}),
            ({}, {"unit_labels": ["INR Mn or Cr"]}), ({}, {"unit_labels": ["Mn"]}),
            ({}, {"unit_labels": ["USD INR Mn"]}), ({}, {"state": "conflicted"}),
            ({}, {"provenance": "unverified"}), ({}, {"resolved_period": {"status": "budget"}})
        ]:
            with self.subTest(change=change, cell=cell):
                citation = {**source, **change, "financial_cells": {"B5": {**fact, **cell}}}
                self.assertEqual(resolve_metric("pat", "12", "FY25", ["R001"], {"R001": citation}, {}), (None, []))

    def test_absolute_ebitda_cannot_become_margin(self):
        fact = dict(value=12, period="FY25", row_label="EBITDA", unit_labels=["INR Mn"])
        self.assertEqual(resolve_metric("ebitda_margin", "12", "FY25", ["R001"],
                         {"R001": {"financial_cells": {"B5": fact}}}, {}), (None, []))

    def test_split_heading_and_magnitude_are_distinct(self):
        from deals.services.financial_evidence import reported_unit
        self.assertEqual(reported_unit("USD m"), "USD Mn")
        self.assertEqual(reported_unit("INR 1,000"), "INR")
        self.assertEqual(reported_unit("Rs in\n'000"), "INR thousand")
        self.assertIsNone(reported_unit("INR Million or Crore"))
