from types import SimpleNamespace
from decimal import Decimal
from django.test import SimpleTestCase, TestCase
from deals.services.financial_snapshot import build_snapshot, period_from_headers, render_main_table, units_from_labels, persist_snapshot, load_snapshot
from deals.models import Deal, DealDocument, FinancialFact, FinancialSnapshot


def document(rows, identity='document', merged=None):
    return SimpleNamespace(id=identity, title='Datapack.xlsx', extraction_manifest={'content_sha256': identity, 'workbook': {'sheet_order': ['Channel Mix']}, 'sheets': [{'name': 'Channel Mix', 'merged_ranges': merged or [], 'cells': [{'coordinate': a, 'value': v} for a,v in rows]}]})


def quarters():
    return [('B1', 'INR Mn'), ('C2', 'FY24 Actual'), ('D2','FY24 Actual'), ('E2','FY24 Actual'), ('F2','FY24 Actual'), ('C3','Q1FY24'), ('D3','Q2FY24'), ('E3','Q3FY24'), ('F3','Q4FY24'), ('B9','Net Sales'), ('C9','159.96326354053537'), ('D9','185.56229774544704'), ('E9','228.04555191607054'), ('F9','213.94716358035714')]


class FinancialSnapshotTests(SimpleTestCase):
    def test_zouk_quarters_retained_and_deterministically_aggregated(self):
        snapshot=build_snapshot([document(quarters())])
        annual=next(c for c in snapshot['cells'] if c['period']['scope']=='annual')
        self.assertEqual(annual['value'],'787518276.78241009000000')
        self.assertEqual(annual['state'],'derived')
        self.assertEqual(len(annual['fact_ids']),4)
        table,gaps=render_main_table(snapshot,{})
        self.assertIn('787.52',table)
        self.assertIn('FY24 Actual',table)

    def test_partial_quarters_are_not_annualized(self):
        snapshot=build_snapshot([document(quarters()[:-2])])
        self.assertFalse(any(c['period']['scope']=='annual' for c in snapshot['cells']))

    def test_unknown_zero_formula_and_unmapped_values_are_retained(self):
        snapshot=build_snapshot([document([('A1','FY25 Actual'),('B2',0),('B3','=X99'),('A4','Unfamiliar financial label'),('B4',-12)])])
        self.assertEqual(len(snapshot['facts']),3)
        self.assertEqual(snapshot['facts'][0]['value'],'0')
        self.assertEqual(snapshot['facts'][1]['state'],'missing_cache')

    def test_quarter_parent_header_does_not_become_annual(self):
        p=period_from_headers(['FY25 Actual','Q2FY25'])
        self.assertEqual((p['scope'],p['index'],p['status']),('quarterly',2,'actual'))
        self.assertEqual(period_from_headers(['H1 FY26 Actual'])['scope'],'half_year')

    def test_currency_never_defaults_to_inr(self):
        self.assertIsNone(units_from_labels(['Mn'])['currency'])
        self.assertIsNone(units_from_labels(['USD INR Mn'])['currency'])

    def test_conflicting_values_are_preserved_and_not_selected(self):
        rows=[('B1','INR Mn'),('C2','FY25 Actual'),('B9','Revenue'),('C9','100')]
        snapshot=build_snapshot([document(rows,identity='one'),document(rows[:-1]+[('C9','101')],identity='two')])
        cell=snapshot['cells'][0]
        self.assertEqual(cell['state'],'conflicted')
        self.assertEqual(len(cell['alternatives']),2)
        self.assertIsNone(cell['value'])

    def test_merged_header_reaches_all_quarter_columns(self):
        rows=[(a,v) for a,v in quarters() if a not in {'D2','E2','F2'}]
        snapshot=build_snapshot([document(rows,merged=['C2:F2'])])
        self.assertTrue(any(c['period']['scope']=='annual' for c in snapshot['cells']))

    def test_source_truncation_is_a_coverage_failure(self):
        doc=document(quarters());doc.extraction_manifest['truncated']=True
        snapshot=build_snapshot([doc])
        self.assertEqual(snapshot['coverage']['status'],'incomplete')

    def test_stock_balances_are_not_summed(self):
        snapshot=build_snapshot([document([(a,'Cash and cash equivalents' if a=='B9' else v) for a,v in quarters()])])
        self.assertFalse(any(c['period']['scope']=='annual' for c in snapshot['cells']))


class FinancialSnapshotPersistenceTests(TestCase):
    def test_replay_and_source_versions_are_immutable(self):
        deal=Deal.objects.create(title='Zouk regression')
        doc=DealDocument.objects.create(deal=deal,title='Datapack.xlsx')
        source=document(quarters(),identity=str(doc.id))
        first=build_snapshot([source]);identity=persist_snapshot(deal,first)
        self.assertEqual(persist_snapshot(deal,first),identity)
        self.assertEqual(FinancialFact.objects.count(),4)
        source.extraction_manifest['content_sha256']='new-version';source.extraction_manifest['sheets'][0]['cells'][-1]['value']='214'
        second=build_snapshot([source]);other=persist_snapshot(deal,second)
        self.assertNotEqual(identity,other)
        self.assertEqual(FinancialSnapshot.objects.count(),2)
        self.assertEqual(load_snapshot(identity)['cells'],first['cells'])


class SnapshotIntegrityTests(SimpleTestCase):
    def test_supported_tax_and_pat_survive_percent_label_with_explicit_amount_unit(self):
        rows=[('B1','INR Mn'),('C2','FY25 Actual'),('B4','PBT'),('C4',100),('B5','Tax'),('C5',25),('B6','PAT%'),('C6',75),('B7','Revenue'),('C7',200)]
        snapshot=build_snapshot([document(rows)])
        table,_=render_main_table(snapshot,{})
        self.assertIn('| Income Tax Expense | 25.00',table)
        self.assertIn('| PAT | 75.00',table)

    def test_missing_finance_costs_do_not_create_a_pbt_assumption(self):
        rows=[('B1','INR Mn'),('C2','FY25 Actual'),('B4','EBITDA'),('C4',100),('B5','Depreciation'),('C5',10),('B7','Revenue'),('C7',200)]
        snapshot=build_snapshot([document(rows)])
        table,_=render_main_table(snapshot,{})
        self.assertIn('| EBIT | 90.00',table)
        self.assertIn('| PBT | Not provided',table)

    def test_source_input_verifier_rejects_tampered_snapshot(self):
        from deals.services.financial_snapshot import verified_cell_value
        snapshot=build_snapshot([document(quarters())])
        annual=next(c for c in snapshot['cells'] if c['period']['scope']=='annual')
        original=verified_cell_value(annual,snapshot['facts'])
        annual['value']='123'
        self.assertNotEqual(original,Decimal(annual['value']))
        table,_=render_main_table(snapshot,{})
        self.assertNotIn('123.00',table)

    def test_native_pdf_financial_table_retains_source_locators(self):
        doc=SimpleNamespace(id='pdf',title='Audited.pdf',extracted_text='',extraction_manifest={'kind':'document_pages','pages':[{'page':3,'provenance':'native_text','status':'complete','text':'Amounts in INR Mn','tables':[[['Metric (INR Mn)','FY25 Actual'],['Revenue','100'],['PAT','10']]]}]})
        snapshot=build_snapshot([doc])
        self.assertEqual(snapshot['facts'][0]['locator']['page'],3)
        table,_=render_main_table(snapshot,{})
        self.assertIn('100.00',table)

    def test_plain_year_headers_and_source_native_units_are_not_dropped(self):
        rows=[('B2',2024),('C2',2025),('A4','Revenues'),('B4',100),('C4',200)]
        snapshot=build_snapshot([document(rows)])
        table,_=render_main_table(snapshot,{})
        self.assertIn('native model units',table)
        self.assertIn('100.00',table)
        self.assertIn('200.00',table)
        self.assertTrue(any(issue['kind']=='units_unknown' for issue in snapshot['issues']))

    def test_annual_year_end_dates_do_not_turn_into_monthly_values(self):
        rows=[('B1','INR Mn'),('C2','2024-03-31'),('D2','2025-03-31'),('B4','Revenue'),('C4',100),('D4',200)]
        snapshot=build_snapshot([document(rows)])
        self.assertEqual({cell['period']['scope'] for cell in snapshot['cells']},{'annual'})

    def test_source_operating_revenue_is_not_conflated_with_total_revenue(self):
        rows=[('B1','INR Mn'),('C2','FY25 Actual'),('B4','Revenue from operations'),('C4',100),('B5','Total Revenue'),('C5',105)]
        snapshot=build_snapshot([document(rows)])
        table,_=render_main_table(snapshot,{})
        self.assertIn('100.00',table)
        self.assertNotIn('105.00',table)
        self.assertEqual(len(snapshot['facts']),2)

    def test_tax_above_net_sales_is_not_assumed_to_be_income_tax(self):
        rows=[('B1','INR Mn'),('C2','FY25 Actual'),('B4','Tax'),('C4',18),('B5','Net Sales'),('C5',100)]
        snapshot=build_snapshot([document(rows)])
        table,_=render_main_table(snapshot,{})
        self.assertIn('| Income Tax Expense | Not provided',table)
        self.assertTrue(any(fact['metric']=='unclassified_tax' for fact in snapshot['facts']))

    def test_annual_summary_survives_monthly_columns_on_the_same_header_row(self):
        rows=[('B1','INR Mn'),('C2','2024-01-31'),('D2','2024-02-29'),('E2','2024-03-31'),('F2','2025-03-31'),('G2','2026-03-31'),('B4','Revenue'),('C4',1),('D4',2),('E4',100),('F4',200),('G4',300)]
        snapshot=build_snapshot([document(rows)])
        annual=[cell for cell in snapshot['cells'] if cell['period']['scope']=='annual']
        self.assertEqual(len(annual),3)
        self.assertEqual(len([cell for cell in snapshot['cells'] if cell['period']['scope']=='monthly']),2)


class PublicationTests(TestCase):
    def test_projection_checks_source_row_and_period_before_serialization(self):
        from deals.services.financial_snapshot import project_snapshot
        from deals.serializers import DealListSerializer

        deal = Deal.objects.create(title='Synthetic target')
        doc = document([('B1', 'INR Cr'), ('C2', 'Standalone FY24 Actual'),
                        ('D2', 'Standalone FY24 Actual'), ('D3', 'Q1FY24'),
                        ('D4', '2023-04-30'), ('B8', 'Revenue'), ('C8', 80),
                        ('D8', 7), ('B19', 'Contribution margin 1'), ('C19', 24),
                        ('B33', 'EBITDA'), ('C33', 2)])
        result = build_snapshot([doc])
        result['id'] = 'synthetic'
        project_snapshot(deal, result)
        ledger = DealListSerializer().get_ledger_financials(deal)
        self.assertEqual((ledger['revenue_cr'], ledger['ebitda_margin_pct']), ('80', '2.5'))
        citations = {}
        _, gaps = render_main_table({**result, 'facts': []}, citations)
        self.assertTrue(any(g['status'] == 'calculation_unverified' for g in gaps))
        self.assertFalse(citations)
        for cell in result['cells']:
            if cell['period']['scope'] != 'annual':
                continue
            wrong = next(f for f in result['facts'] if f['value'] == ('7' if cell['metric'] == 'revenue' else '24'))
            cell.update(fact_ids=[wrong['id']], selected_fact_ids=[wrong['id']],
                        value=str(int(wrong['value']) * 10000000))
        project_snapshot(deal, result)
        ledger = DealListSerializer().get_ledger_financials(deal)
        self.assertFalse(ledger and (ledger['revenue_cr'] or ledger['ebitda_margin_pct']))


class GroundedStatementTests(SimpleTestCase):
    def test_cross_sheet_roundoff_preserves_statement_locator_and_real_conflicts(self):
        doc = document([('B1', 'INR'), ('C2', 'FY25 Actual'), ('B4', 'Total Revenue'),
                        ('C4', '12345678.00000001')])
        doc.extraction_manifest['sheets'][0]['name'] = 'Assumptions'
        statement = document([('B1', 'INR Mn'), ('C2', 'FY25 Actual'), ('B4', 'Total Revenue'),
                              ('C4', '12.345678')]).extraction_manifest['sheets'][0]
        statement['name'] = 'P&L Statement'
        doc.extraction_manifest['sheets'].append(statement)
        citations = {}
        table, _ = render_main_table(build_snapshot([doc]), citations)
        self.assertIn('12.35', table)
        self.assertEqual(citations['1']['location'], 'P&L Statement!C4')
        statement['cells'][-1]['value'] = '12.345679'
        self.assertEqual(build_snapshot([doc])['cells'][0]['state'], 'conflicted')

    def test_missing_grid_is_flagged_and_numbers_do_not_supply_the_scale(self):
        doc = SimpleNamespace(id='pdf', title='Scan', extraction_manifest={'pages': [
            dict(page=2, text='45%\n55%\nEBITDA%', status='complete', provenance='native_text'),
            dict(page=3, text='INR', status='complete', provenance='native_text',
                 tables=[[['Metric', 'FY25'], ['Operating Revenue', '1,000']]])]})
        result = build_snapshot([doc])
        self.assertIn('financial_layout_missing', [i['kind'] for i in result['issues']])
        self.assertEqual(result['facts'][0]['units']['scale'], '1')
        self.assertEqual(result['facts'][0]['metric'], 'revenue')

    def test_monthly_revenue_needs_twelve_distinct_month_ends_on_one_row(self):
        import calendar
        from datetime import date
        from deals.services.financial_snapshot import verified_cell_value
        rows = [('A1', 'INR Mn'), ('A7', 'Operating Revenue')]
        for offset, col in enumerate('BCDEFGHIJKLM'):
            month = (offset + 3) % 12 + 1
            year = 2024 if month > 3 else 2025
            end = date(year, month, calendar.monthrange(year, month)[1])
            rows.extend([(col+'2', 'FY25'), (col+'3', f'Q{offset//3+1}FY25'),
                         (col+'4', end.isoformat()), (col+'7', offset)])
        result = build_snapshot([document(rows)])
        annual, = [c for c in result['cells'] if c['period']['scope'] == 'annual']
        self.assertEqual(verified_cell_value(annual, result['facts']), Decimal('66000000'))
        self.assertIsNone(verified_cell_value(annual, result['facts'][:-1]))
        self.assertEqual(annual['period']['status'], 'unknown')
        mixed = build_snapshot([document(rows + [('M1', 'Projected>>')])])
        self.assertIn('mixed_monthly_status', [i['kind'] for i in mixed['issues']])
        self.assertFalse(any(c['period']['scope']=='annual' for c in mixed['cells']))
        for altered in (rows[:-1], rows[:-1] + [('M8', 11), ('A8', 'Operating Revenue')],
                        rows[:-2] + [('M4', '2024-03-31'), ('M7', 11)]):
            self.assertFalse(any(c['period']['scope'] == 'annual' for c in build_snapshot([document(altered)])['cells']))

    def test_selector_values_beat_dropdown_choices_and_nonfinancial_sales_rows(self):
        from datetime import datetime
        rows = [('B4', 'Currency'), ('C4', 'INR'), ('F4', 'INR'), ('F5', 'USD'),
                ('B5', 'Units'), ('C5', 'Millions'), ('I4', 'Thousands'), ('I5', 'Millions'),
                ('D9', 'Actual'), ('E9', 'Proj'), ('D10', datetime(2025, 3, 31)),
                ('E10', datetime(2026, 3, 31)), ('B31', 'Total revenue'), ('D31', 40), ('E31', 45)]
        doc = document(rows)
        doc.extraction_manifest['sheets'][0]['name'] = 'Income statement'
        staff = document([('B1','INR Mn'), ('D2','FY25 Actual'), ('B17','Sales'), ('D17',2)])
        staff.extraction_manifest['sheets'][0]['name'] = 'Employee expense'
        doc.extraction_manifest['sheets'].extend(staff.extraction_manifest['sheets'])
        result = build_snapshot([doc])
        table, _ = render_main_table(result, {})
        self.assertIn('FY25 Actual | FY26 Forecast', table)
        self.assertIn('40.00 [R001] | 45.00 [R002]', table)
        self.assertEqual([f['units']['currency'] for f in result['facts'] if f['metric']=='revenue'], ['INR','INR'])

    def test_four_unnamed_quarters_cannot_create_a_fiscal_year(self):
        rows = [(a, v.replace('FY24', '') if isinstance(v, str) else v) for a,v in quarters()]
        snapshot = build_snapshot([document(rows)])
        self.assertFalse(any(c['period']['scope']=='annual' for c in snapshot['cells']))

    def test_flattened_chart_inside_detected_table_remains_unverified(self):
        doc = SimpleNamespace(id='chart', title='Deck', extraction_manifest={'pages': [
            dict(page=2, status='complete', provenance='native_text', layout_review='multiple_percentages_in_cell',
                 tables=[[['Metric (INR Mn)', 'FY25'], ['EBITDA', '45']]])]})
        result = build_snapshot([doc])
        self.assertEqual(result['cells'], [])
        self.assertIn('multiple_percentages_in_cell', [i['kind'] for i in result['issues']])

    def test_report_validation_requires_the_selected_statement_and_original_row(self):
        from deals.services.financial_snapshot import validate_report
        rows = [('B1','INR Mn'), ('C2','FY25 Actual'), ('B4','Revenue'), ('C4', 20),
                ('B5','EBITDA'), ('C5', 4)]
        snap = build_snapshot([document(rows)])
        table, _ = render_main_table(snap, {})
        self.assertEqual(validate_report(table, snap)['status'], 'supported')
        for changed in [table.replace('EBITDA', 'Contribution Margin'), table.replace('4.00', '4.00%')]:
            self.assertEqual(validate_report(changed, snap)['status'], 'unverified')
        self.assertEqual(validate_report(table, {**snap, 'facts': []})['status'], 'unverified')


class FrozenInputTests(TestCase):
    def test_trace_pins_analysis_and_excludes_later_workbooks(self):
        import hashlib
        import json
        from io import StringIO
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from django.core.management import call_command, CommandError
        from deals.models import DealAnalysis

        deal = Deal.objects.create(title='Synthetic audit')
        doc = DealDocument.objects.create(deal=deal, title='one.xlsx',
                                          extraction_manifest=document(quarters()).extraction_manifest)
        report = DealAnalysis.objects.create(deal=deal, version=1, analysis_json={'analyst_report': 'First'})
        DealAnalysis.objects.create(deal=deal, version=2, analysis_json={'analyst_report': 'Later'})
        DealDocument.objects.create(deal=deal, title='two.xlsx',
                                    extraction_manifest=document(quarters(), 'other').extraction_manifest)
        pin = dict(deal_id=str(deal.pk), analysis_id=str(report.pk), input_document_ids=[str(doc.pk)],
                   analyst_report_sha256=hashlib.sha256(b'First').hexdigest())
        with TemporaryDirectory() as tmp:
            cohort, output = Path(tmp)/'pins.json', Path(tmp)/'out.json'
            cohort.write_text(json.dumps([pin]))
            options = dict(cohort_file=str(cohort), output=str(output), trace=True, stdout=StringIO())
            call_command('audit_financial_pipeline', **options)
            result, = json.loads(output.read_text())
            self.assertEqual(result['source_analysis_id'], str(report.pk))
            self.assertEqual(result['coverage']['source_count'], 1)
            self.assertEqual(len(result['trace'][0]['inputs']), 4)
            self.assertNotIn('snapshot_table', options['stdout'].getvalue())
            self.assertFalse(FinancialSnapshot.objects.exists())
            report.analysis_json = {'analyst_report': 'Edited'}
            report.save()
            with self.assertRaises(CommandError):
                call_command('audit_financial_pipeline', **options)

    def test_total_revenue_requires_review_and_ambiguous_target_blocks_sync(self):
        from deals.services.financial_snapshot import project_snapshot
        from deals.models import VentureIntelligenceCompanyProfile, VentureIntelligenceCompanyRelation
        deal = Deal.objects.create(title='Synthetic target')
        snapshot = build_snapshot([document([('A1','INR Mn'), ('B2','FY25 Actual Standalone'),
                                             ('A3','Total Revenue'), ('B3',10)])])
        project_snapshot(deal, snapshot)
        row = deal.vi_relations.get().company_profile.financial_statements.get()
        self.assertNotIn('revenue', row.data)
        self.assertEqual(row.provenance['metrics']['revenue']['status'], 'definition_review')
        other = VentureIntelligenceCompanyProfile.objects.create(name='Second', company_type='private',
                                                                  data_source='internal_documents')
        VentureIntelligenceCompanyRelation.objects.create(deal=deal, company_profile=other, relation_type='target')
        self.assertEqual(project_snapshot(deal, snapshot)['status'], 'not_synced')
        self.assertFalse(other.financial_statements.exists())
