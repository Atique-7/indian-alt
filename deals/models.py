import uuid
from django.conf import settings
from django.contrib.postgres.indexes import GinIndex
from django.db import models
from banks.models import Bank
from contacts.models import Contact
# Use string reference to avoid import collision with HTTP requests library
# Using string reference 'api_requests.Request' in ForeignKey to avoid circular imports


class DealPriority(models.TextChoices):
    HIGH = 'High', 'High'
    MEDIUM = 'Medium', 'Medium'
    LOW = 'Low', 'Low'


class DealStatus(models.TextChoices):
    NEW = 'New', 'New'
    INTERESTING = 'Interesting', 'Interesting'
    SEMI_INTERESTING = 'Semi Interesting', 'Semi Interesting'
    TO_PASS = 'To Pass', 'To Pass'
    PASSED = 'Passed', 'Passed'
    PORTFOLIO = 'Portfolio', 'Portfolio'


class FundClassificationState(models.TextChoices):
    EXPLICIT = 'EXPLICIT', 'Explicit'
    DEFAULTED = 'DEFAULTED', 'Defaulted'
    UNCERTAIN = 'UNCERTAIN', 'Uncertain'


class FundClassificationSourceType(models.TextChoices):
    WORKBOOK = 'WORKBOOK', 'Fund workbook'
    ANALYST_REVIEW = 'ANALYST_REVIEW', 'Analyst review'
    USER_INPUT = 'USER_INPUT', 'User input'
    LEGACY_IMPORT = 'LEGACY_IMPORT', 'Legacy import'
    SYSTEM_DEFAULT = 'SYSTEM_DEFAULT', 'System default'


class Deal(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    title = models.TextField(blank=True, null=True)
    bank = models.ForeignKey(
        Bank,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='deals',
        db_column='bank_id'
    )
    priority = models.CharField(
        max_length=20,
        choices=DealPriority.choices,
        default=DealPriority.MEDIUM,
        blank=True,
        null=True,
        db_column='priority'
    )
    deal_status = models.CharField(
        max_length=20,
        choices=DealStatus.choices,
        default=DealStatus.NEW,
        db_column='deal_status'
    )
    rejection_reason = models.TextField(blank=True, null=True)
    received_at = models.DateField(
        null=True,
        blank=True,
        db_index=True,
        help_text='Business date on which the fund received the deal.',
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    deal_summary = models.TextField(blank=True, null=True)
    funding_ask = models.TextField(blank=True, null=True)
    industry = models.TextField(blank=True, null=True)
    sector = models.TextField(blank=True, null=True)
    comments = models.TextField(blank=True, null=True)
    deal_details = models.TextField(blank=True, null=True)
    is_female_led = models.BooleanField(default=False)
    management_meeting = models.BooleanField(default=False)
    funding_ask_for = models.TextField(blank=True, null=True)
    company_details = models.TextField(blank=True, null=True)
    business_proposal_stage = models.BooleanField(default=False)
    ic_stage = models.BooleanField(default=False)
    request = models.ForeignKey(
        'api_requests.Request',  # String reference to avoid import collision
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='deals',
        db_column='request_id'
    )
    # Responsible users for this deal
    responsibility = models.ManyToManyField(
        'accounts.Profile',
        related_name='deals',
        blank=True,
        help_text='Profiles responsible for this deal'
    )
    reasons_for_passing = models.TextField(blank=True, null=True)
    city = models.TextField(blank=True, null=True)
    state = models.TextField(blank=True, null=True)
    country = models.TextField(blank=True, null=True)
    bank_name = models.TextField(blank=True, null=True, help_text="Raw bank name extracted from analysis")
    primary_contact_name = models.TextField(blank=True, null=True, help_text="Raw contact name extracted from analysis")
    # Originally: ArrayField(models.UUIDField(), ...) for Postgres.
    # Used for additional contacts beyond the primary_contact.
    # Now stored as JSON list for SQLite/Postgres compatibility.
    other_contacts = models.JSONField(
        default=list,
        blank=True,
        null=True,
        help_text='Array of contact UUIDs (not FK-enforced)'
    )
    primary_contact = models.ForeignKey(
        Contact,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='primary_deals',
        db_column='primary_contact'
    )
    additional_contacts = models.ManyToManyField(
        Contact,
        related_name='additional_deals',
        blank=True,
        help_text='Additional contacts linked to this deal beyond the primary contact'
    )
    fund = models.TextField(default='FUND3')
    fund_classification_state = models.CharField(
        max_length=20,
        choices=FundClassificationState.choices,
        default=FundClassificationState.DEFAULTED,
        db_index=True,
    )
    fund_classification_source_type = models.CharField(
        max_length=30,
        choices=FundClassificationSourceType.choices,
        default=FundClassificationSourceType.SYSTEM_DEFAULT,
    )
    fund_classification_source_id = models.CharField(
        max_length=500,
        default='default:FUND3',
    )
    fund_classification_reviewed_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='reviewed_deal_fund_classifications',
    )
    fund_classification_reviewed_at = models.DateTimeField(null=True, blank=True)
    legacy_investment_bank = models.TextField(blank=True, null=True)
    priority_rationale = models.TextField(blank=True, null=True)
    # Originally: ArrayField(models.TextField(), ...) for Postgres.
    # Now stored as JSON list for SQLite/Postgres compatibility.
    themes = models.JSONField(
        default=list,
        blank=True,
        help_text='Array of theme tags'
    )
    is_indexed = models.BooleanField(
        default=False,
        help_text='Whether this deal data has been vectorized and stored in the vector database'
    )
    extracted_text = models.TextField(blank=True, null=True, help_text='Combined text from linked source (Email/Files) for RAG context')
    
    source_onedrive_id = models.CharField(
        max_length=255,
        null=True,
        blank=True,
        help_text='The OneDrive/SharePoint folder ID this deal was created from'
    )
    source_drive_id = models.CharField(
        max_length=255,
        null=True,
        blank=True,
        help_text='The OneDrive/SharePoint Drive ID this deal belongs to'
    )
    folder_not_available = models.BooleanField(
        default=False,
        db_index=True,
        help_text='Whether the deal has been confirmed not to have a OneDrive folder'
    )
    folder_file_count = models.PositiveIntegerField(null=True, blank=True)
    folder_readable_file_count = models.PositiveIntegerField(null=True, blank=True, db_index=True)
    folder_last_scanned_at = models.DateTimeField(null=True, blank=True)
    source_email_id = models.CharField(
        max_length=255,
        null=True,
        blank=True,
        help_text='The Microsoft Graph ID of the email this deal was created from'
    )

    # Background Processing Tracking
    processing_status = models.CharField(
        max_length=20,
        default='idle',
        choices=[
            ('idle', 'Idle'),
            ('processing', 'Processing Background Files'),
            ('completed', 'Completed'),
            ('failed', 'Failed'),
        ],
        help_text='Status of background file processing from OneDrive'
    )
    processing_error = models.TextField(blank=True, null=True)
    analysis_prompt = models.TextField(
        blank=True,
        null=True,
        help_text='Deal-specific analysis directive appended to the AI personality for full rewrites and analysis runs.'
    )
    competitor_candidates = models.JSONField(
        default=list,
        blank=True,
        null=True,
        help_text='Array of competitor candidate objects found by AI research'
    )

    class Meta:
        db_table = 'deal'
        ordering = ['-received_at', '-created_at', 'title']
        verbose_name = 'Deal'
        verbose_name_plural = 'Deals'
        indexes = [
            models.Index(fields=['-created_at']),
            models.Index(fields=['priority']),
            models.Index(fields=['deal_status']),
            models.Index(fields=['bank']),
            GinIndex(fields=['title'], name='deal_title_trgm', opclasses=['gin_trgm_ops']),
            GinIndex(fields=['industry'], name='deal_industry_trgm', opclasses=['gin_trgm_ops']),
            GinIndex(fields=['sector'], name='deal_sector_trgm', opclasses=['gin_trgm_ops']),
            GinIndex(fields=['city'], name='deal_city_trgm', opclasses=['gin_trgm_ops']),
            GinIndex(fields=['state'], name='deal_state_trgm', opclasses=['gin_trgm_ops']),
            GinIndex(fields=['country'], name='deal_country_trgm', opclasses=['gin_trgm_ops']),
            GinIndex(fields=['bank_name'], name='deal_bank_name_trgm', opclasses=['gin_trgm_ops']),
            GinIndex(fields=['legacy_investment_bank'], name='deal_legacy_bank_trgm', opclasses=['gin_trgm_ops']),
            GinIndex(fields=['primary_contact_name'], name='deal_contact_name_trgm', opclasses=['gin_trgm_ops']),
        ]
        constraints = [
            models.CheckConstraint(
                condition=models.Q(deal_status__in=DealStatus.values),
                name='deal_status_is_canonical',
            ),
            models.CheckConstraint(
                condition=models.Q(
                    fund_classification_state__in=[
                        FundClassificationState.EXPLICIT,
                        FundClassificationState.DEFAULTED,
                        FundClassificationState.UNCERTAIN,
                    ]
                ),
                name='deal_valid_fund_classification_state',
            ),
            models.CheckConstraint(
                condition=(
                    models.Q(fund_classification_state__in=[
                        FundClassificationState.DEFAULTED,
                        FundClassificationState.UNCERTAIN,
                    ])
                    | (
                        ~models.Q(fund_classification_source_type='')
                        & ~models.Q(fund_classification_source_id='')
                    )
                    | (
                        models.Q(fund_classification_reviewed_by__isnull=False)
                        & models.Q(fund_classification_reviewed_at__isnull=False)
                    )
                ),
                name='deal_explicit_fund_has_provenance',
            ),
            models.CheckConstraint(
                condition=(
                    models.Q(
                        fund_classification_reviewed_by__isnull=True,
                        fund_classification_reviewed_at__isnull=True,
                    )
                    | models.Q(
                        fund_classification_reviewed_by__isnull=False,
                        fund_classification_reviewed_at__isnull=False,
                    )
                ),
                name='deal_fund_reviewer_fields_paired',
            ),
        ]

    def __str__(self):
        return self.title or f'Deal {self.id}'

    @property
    def latest_analysis(self):
        return self.analyses.order_by('-version', '-created_at').first()

    @property
    def initial_analysis_record(self):
        analysis = self.analyses.filter(analysis_kind=AnalysisKind.INITIAL).order_by('version', 'created_at').first()
        return analysis or self.analyses.order_by('version', 'created_at').first()

    @property
    def latest_supplemental_analysis_record(self):
        return self.analyses.filter(analysis_kind=AnalysisKind.SUPPLEMENTAL).order_by('-version', '-created_at').first()

    @property
    def thinking(self):
        analysis = self.latest_analysis
        return analysis.thinking if analysis else None

    @property
    def ambiguities(self):
        analysis = self.latest_analysis
        return analysis.ambiguities if analysis else []

    @property
    def analysis_json(self):
        analysis = self.latest_analysis
        return analysis.analysis_json if analysis else {}

    @staticmethod
    def _normalize_analysis_record(analysis):
        if not analysis:
            return None

        analysis_json = analysis.analysis_json if isinstance(analysis.analysis_json, dict) else {}
        metadata = analysis_json.get('metadata') if isinstance(analysis_json.get('metadata'), dict) else {}
        canonical_snapshot = analysis_json.get('canonical_snapshot')
        if not isinstance(canonical_snapshot, dict):
            canonical_snapshot = {
                'deal_model_data': analysis_json.get('deal_model_data') if isinstance(analysis_json.get('deal_model_data'), dict) else {},
                'analyst_report': analysis_json.get('analyst_report', ''),
                'metadata': {
                    'ambiguous_points': metadata.get('ambiguous_points', []),
                },
            }

        report = analysis_json.get('analyst_report')
        if not isinstance(report, str):
            report = ''

        return {
            'version': analysis.version,
            'kind': analysis.analysis_kind,
            'thinking': analysis.thinking,
            'ambiguities': analysis.ambiguities,
            'analysis_json': analysis_json,
            'report': report,
            'created_at': analysis.created_at.isoformat() if analysis.created_at else None,
            'documents_analyzed': metadata.get('documents_analyzed', []),
            'analysis_input_files': metadata.get('analysis_input_files', []),
            'failed_files': metadata.get('failed_files', []),
            'canonical_snapshot': canonical_snapshot,
        }

    @property
    def initial_analysis(self):
        return self._normalize_analysis_record(self.initial_analysis_record)

    @property
    def current_analysis(self):
        current = self._normalize_analysis_record(self.latest_analysis)
        if current:
            return current

        fallback_report = self.deal_summary or ""
        return {
            'version': None,
            'kind': AnalysisKind.INITIAL,
            'thinking': None,
            'ambiguities': [],
            'analysis_json': {},
            'report': fallback_report,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'documents_analyzed': [],
            'analysis_input_files': [],
            'failed_files': [],
            'canonical_snapshot': {
                'deal_model_data': {},
                'analyst_report': fallback_report,
                'metadata': {'ambiguous_points': []},
            },
        }

    @property
    def analysis_history(self):
        analyses = self.analyses.order_by('version', 'created_at')
        return [self._normalize_analysis_record(analysis) for analysis in analyses]


class DealFieldProvenance(models.Model):
    class SourceType(models.TextChoices):
        AI = 'AI', 'AI'
        SHEET = 'SHEET', 'Spreadsheet'
        HUMAN = 'HUMAN', 'Human'
        ONEDRIVE = 'ONEDRIVE', 'OneDrive'

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    deal = models.ForeignKey(Deal, on_delete=models.CASCADE, related_name='field_provenance')
    field_name = models.CharField(max_length=100)
    source_type = models.CharField(max_length=10, choices=SourceType.choices)
    source_id = models.CharField(max_length=500, blank=True, default='')
    previous_value = models.JSONField(null=True, blank=True)
    value = models.JSONField(null=True, blank=True)
    changed_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='deal_field_changes',
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at', '-id']
        indexes = [
            models.Index(fields=['deal', 'field_name', '-created_at'], name='deals_dealf_deal_id_229bea_idx'),
            models.Index(fields=['source_type', '-created_at'], name='deals_dealf_source__ad70c1_idx'),
        ]


class DealPassReasonRemediationAudit(models.Model):
    """Append-only provenance for human remediation of legacy pass reasons."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    deal = models.ForeignKey(
        Deal,
        on_delete=models.CASCADE,
        related_name='pass_reason_remediation_audits',
    )
    actor = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        related_name='deal_pass_reason_remediations',
    )
    previous_reason = models.TextField(blank=True, null=True)
    new_reason = models.TextField()
    deal_updated_at = models.DateTimeField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'deal_pass_reason_remediation_audit'
        ordering = ['-created_at']
        indexes = [models.Index(fields=['deal', '-created_at'])]


class DealReceiptDateSuggestion(models.Model):
    class SourceType(models.TextChoices):
        WORKBOOK = 'WORKBOOK', 'Approved workbook'
        SOURCE_EMAIL = 'SOURCE_EMAIL', 'Linked source email'
        ANALYST = 'ANALYST', 'Analyst evidence'

    class Status(models.TextChoices):
        PENDING = 'PENDING', 'Pending review'
        CONFLICT = 'CONFLICT', 'Conflicting evidence'
        ACCEPTED = 'ACCEPTED', 'Accepted'
        REJECTED = 'REJECTED', 'Rejected'

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    deal = models.ForeignKey(Deal, on_delete=models.CASCADE, related_name='receipt_date_suggestions')
    proposed_date = models.DateField()
    source_type = models.CharField(max_length=20, choices=SourceType.choices)
    source_id = models.CharField(max_length=1000)
    evidence = models.JSONField(default=dict)
    confidence = models.FloatField(default=1.0)
    status = models.CharField(max_length=20, choices=Status.choices, default=Status.PENDING, db_index=True)
    reviewed_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='reviewed_receipt_date_suggestions',
    )
    reviewed_at = models.DateTimeField(null=True, blank=True)
    review_note = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = 'deal_receipt_date_suggestion'
        ordering = ['-created_at']
        constraints = [
            models.UniqueConstraint(
                fields=['deal', 'proposed_date', 'source_type', 'source_id'],
                name='unique_deal_receipt_date_source_suggestion',
            ),
            models.CheckConstraint(
                condition=(
                    models.Q(reviewed_by__isnull=True, reviewed_at__isnull=True)
                    | models.Q(reviewed_by__isnull=False, reviewed_at__isnull=False)
                ),
                name='receipt_suggestion_reviewer_fields_paired',
            ),
        ]
        indexes = [
            models.Index(fields=['deal', 'status']),
            models.Index(fields=['status', 'proposed_date']),
        ]


class DealReceiptDateAudit(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    deal = models.ForeignKey(Deal, on_delete=models.CASCADE, related_name='receipt_date_audits')
    suggestion = models.ForeignKey(
        DealReceiptDateSuggestion,
        on_delete=models.PROTECT,
        related_name='acceptance_audits',
    )
    previous_date = models.DateField(null=True, blank=True)
    new_date = models.DateField()
    source_type = models.CharField(max_length=20)
    source_id = models.CharField(max_length=1000)
    evidence = models.JSONField(default=dict)
    reviewer = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        related_name='deal_receipt_date_audits',
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'deal_receipt_date_audit'
        ordering = ['-created_at']
        indexes = [models.Index(fields=['deal', '-created_at'])]


class AnalysisKind(models.TextChoices):
    INITIAL = 'initial', 'Initial'
    SUPPLEMENTAL = 'supplemental', 'Supplemental'


class DealAnalysis(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    deal = models.ForeignKey(
        Deal,
        on_delete=models.CASCADE,
        related_name='analyses'
    )
    version = models.IntegerField(default=1)
    analysis_kind = models.CharField(
        max_length=20,
        choices=AnalysisKind.choices,
        default=AnalysisKind.INITIAL,
    )
    thinking = models.TextField(blank=True, null=True, help_text='Internal reasoning process of the AI')
    ambiguities = models.JSONField(default=list, blank=True, help_text='List of ambiguous points identified during analysis')
    analysis_json = models.JSONField(default=dict, blank=True, help_text='Full raw JSON output from the AI analysis')
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'deal_analysis'
        ordering = ['-version', '-created_at']

    def __str__(self):
        return f"Analysis v{self.version} for {self.deal.title}"


class DealContradiction(models.Model):
    class ReviewStatus(models.TextChoices):
        UNREVIEWED = "UNREVIEWED", "Unreviewed"
        CONFIRMED = "CONFIRMED", "Confirmed"
        DISMISSED = "DISMISSED", "Dismissed"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    deal = models.ForeignKey(
        Deal,
        on_delete=models.CASCADE,
        related_name="contradictions",
    )
    fingerprint = models.CharField(max_length=64)
    subject = models.TextField()
    metric = models.CharField(max_length=80)
    period = models.CharField(max_length=80, blank=True, default="")
    unit = models.CharField(max_length=80, blank=True, default="")
    classification = models.CharField(max_length=40, db_index=True)
    confidence = models.FloatField(default=0)
    materiality = models.CharField(max_length=20, default="unknown")
    rationale = models.TextField()
    left_claim = models.JSONField(default=dict)
    right_claim = models.JSONField(default=dict)
    classifier_version = models.CharField(max_length=40, default="1")
    model_used = models.CharField(max_length=200, blank=True, default="")
    audit_log = models.ForeignKey(
        "ai_orchestrator.AIAuditLog",
        on_delete=models.SET_NULL,
        related_name="detected_contradictions",
        null=True,
        blank=True,
    )
    review_status = models.CharField(
        max_length=20,
        choices=ReviewStatus.choices,
        default=ReviewStatus.UNREVIEWED,
        db_index=True,
    )
    analyst_comment = models.TextField(blank=True, default="")
    reviewed_by = models.ForeignKey(
        "accounts.Profile",
        on_delete=models.SET_NULL,
        related_name="reviewed_contradictions",
        null=True,
        blank=True,
    )
    reviewed_at = models.DateTimeField(null=True, blank=True)
    detected_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "deal_contradiction"
        ordering = ["-detected_at", "-updated_at"]
        constraints = [
            models.UniqueConstraint(
                fields=["deal", "fingerprint"],
                name="unique_deal_contradiction_fingerprint",
            ),
        ]
        indexes = [
            models.Index(fields=["deal", "review_status"]),
            models.Index(fields=["deal", "classification"]),
        ]

    def __str__(self):
        return f"{self.deal}: {self.metric} ({self.classification})"


class DealRelationshipContext(models.Model):
    class RelationshipType(models.TextChoices):
        COMPETITOR = 'competitor', 'Competitor'
        SISTER_COMPANY = 'sister_company', 'Sister Company'
        PARENT_COMPANY = 'parent_company', 'Parent Company'
        SUBSIDIARY = 'subsidiary', 'Subsidiary'
        COMPARABLE = 'comparable', 'Comparable'
        CUSTOMER = 'customer', 'Customer'
        VENDOR = 'vendor', 'Vendor'
        OTHER = 'other', 'Other'

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    deal = models.ForeignKey(
        Deal,
        on_delete=models.CASCADE,
        related_name='relationship_contexts',
    )
    related_deal = models.ForeignKey(
        Deal,
        on_delete=models.CASCADE,
        related_name='related_to_contexts',
        null=True,
        blank=True,
    )
    relationship_type = models.CharField(
        max_length=40,
        choices=RelationshipType.choices,
        default=RelationshipType.COMPARABLE,
    )
    notes = models.TextField(blank=True, null=True)
    selected_deal_ids = models.JSONField(default=list, blank=True)
    selected_document_ids = models.JSONField(default=list, blank=True)
    selected_chunk_ids = models.JSONField(default=list, blank=True)
    created_by = models.ForeignKey(
        'accounts.Profile',
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'deal_relationship_context'
        ordering = ['-created_at']
        indexes = [
            models.Index(fields=['deal', 'relationship_type']),
            models.Index(fields=['related_deal']),
        ]

    def __str__(self):
        target = self.related_deal.title if self.related_deal else "Selected deals"
        return f"{self.deal.title} -> {target} ({self.relationship_type})"


class DealGeneratedDocument(models.Model):
    class DocumentKind(models.TextChoices):
        DIRECTIVE = 'directive', 'Directive Document'
        IC_NOTE = 'ic_note', 'IC Note'
        FINANCIAL_MODEL = 'financial_model', 'Financial Model'
        DILIGENCE_MEMO = 'diligence_memo', 'Diligence Memo'
        RISK_REGISTER = 'risk_register', 'Risk Register'
        OTHER = 'other', 'Other'

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    deal = models.ForeignKey(
        Deal,
        on_delete=models.CASCADE,
        related_name='generated_documents',
    )
    title = models.CharField(max_length=255)
    kind = models.CharField(max_length=40, choices=DocumentKind.choices, default=DocumentKind.DIRECTIVE)
    directive = models.TextField()
    content = models.TextField(blank=True, null=True)
    selected_deal_ids = models.JSONField(default=list, blank=True)
    selected_document_ids = models.JSONField(default=list, blank=True)
    selected_chunk_ids = models.JSONField(default=list, blank=True)
    audit_log_id = models.CharField(max_length=255, blank=True, null=True)
    created_by = models.ForeignKey(
        'accounts.Profile',
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'deal_generated_document'
        ordering = ['-created_at']
        indexes = [
            models.Index(fields=['deal', 'kind']),
        ]

    def __str__(self):
        return f"{self.title} ({self.deal.title})"


class DocumentType(models.TextChoices):
    PITCH_DECK = 'Pitch Deck', 'Pitch Deck'
    FINANCIALS = 'Financials', 'Financials'
    LEGAL = 'Legal', 'Legal'
    TERM_SHEET = 'Term Sheet', 'Term Sheet'
    KYC = 'KYC', 'KYC'
    MEMO = 'Memo', 'Memo'
    OTHER = 'Other', 'Other'


class InitialAnalysisStatus(models.TextChoices):
    NOT_SELECTED = 'not_selected', 'Not Selected'
    SELECTED_AND_ANALYZED = 'selected_and_analyzed', 'Selected And Analyzed'
    SELECTED_FAILED = 'selected_failed', 'Selected Failed'


class ExtractionMode(models.TextChoices):
    DOCPROC_REMOTE = 'docproc_remote', 'Docproc Remote'
    MULTIMODAL_MODEL = 'multimodal_model', 'Multimodal Model'
    FALLBACK_TEXT = 'fallback_text', 'Fallback Text'


class TranscriptionStatus(models.TextChoices):
    PENDING = 'pending', 'Pending'
    PARTIAL = 'partial', 'Partial'
    COMPLETE = 'complete', 'Complete'
    FAILED = 'failed', 'Failed'


class ChunkingStatus(models.TextChoices):
    NOT_CHUNKED = 'not_chunked', 'Not Chunked'
    CHUNKED = 'chunked', 'Chunked'
    FAILED = 'failed', 'Failed'


class FolderAnalysisDocument(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    audit_log = models.ForeignKey(
        'ai_orchestrator.AIAuditLog',
        on_delete=models.CASCADE,
        related_name='analysis_documents',
    )
    source_file_id = models.CharField(max_length=255, db_index=True)
    source_drive_id = models.CharField(max_length=255, blank=True, default="")
    file_name = models.TextField()
    file_path = models.TextField(blank=True, default="")
    document_type = models.CharField(
        max_length=50,
        choices=DocumentType.choices,
        default=DocumentType.OTHER,
    )
    raw_extracted_text = models.TextField(blank=True, default="")
    normalized_text = models.TextField(blank=True, default="")
    evidence_json = models.JSONField(default=dict, blank=True)
    source_map_json = models.JSONField(default=dict, blank=True)
    table_json = models.JSONField(default=list, blank=True)
    key_metrics_json = models.JSONField(default=list, blank=True)
    reasoning = models.TextField(blank=True, null=True)
    extraction_mode = models.CharField(
        max_length=40,
        choices=ExtractionMode.choices,
        blank=True,
        null=True,
    )
    transcription_status = models.CharField(
        max_length=20,
        choices=TranscriptionStatus.choices,
        default=TranscriptionStatus.PENDING,
    )
    chunking_status = models.CharField(
        max_length=20,
        choices=ChunkingStatus.choices,
        default=ChunkingStatus.NOT_CHUNKED,
    )
    quality_flags = models.JSONField(default=list, blank=True)
    render_metadata = models.JSONField(default=dict, blank=True)
    extraction_manifest = models.JSONField(default=dict, blank=True)
    is_indexed = models.BooleanField(default=False)
    chunk_count = models.PositiveIntegerField(default=0)
    error_message = models.TextField(blank=True, null=True)
    last_transcribed_at = models.DateTimeField(blank=True, null=True)
    last_chunked_at = models.DateTimeField(blank=True, null=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['-updated_at', '-created_at']
        unique_together = [('audit_log', 'source_file_id')]
        indexes = [
            models.Index(fields=['audit_log', 'source_file_id']),
            models.Index(fields=['audit_log', 'transcription_status']),
            models.Index(fields=['audit_log', 'is_indexed']),
        ]

    def __str__(self):
        return f"{self.file_name} [{self.audit_log_id}]"


class DealDocument(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    deal = models.ForeignKey(
        Deal,
        on_delete=models.CASCADE,
        related_name='documents'
    )
    title = models.TextField()
    document_type = models.CharField(
        max_length=50,
        choices=DocumentType.choices,
        default=DocumentType.OTHER
    )
    onedrive_id = models.TextField(blank=True, null=True)
    file_url = models.URLField(max_length=2000, blank=True, null=True)
    extracted_text = models.TextField(blank=True, null=True)
    normalized_text = models.TextField(blank=True, null=True)
    evidence_json = models.JSONField(default=dict, blank=True)
    source_map_json = models.JSONField(default=dict, blank=True)
    table_json = models.JSONField(default=list, blank=True)
    key_metrics_json = models.JSONField(default=list, blank=True)
    reasoning = models.TextField(blank=True, null=True)
    extraction_manifest = models.JSONField(default=dict, blank=True)
    is_indexed = models.BooleanField(default=False)
    is_ai_analyzed = models.BooleanField(
        default=False,
        help_text='Whether this document was included in the AI summary generation'
    )
    initial_analysis_status = models.CharField(
        max_length=40,
        choices=InitialAnalysisStatus.choices,
        default=InitialAnalysisStatus.NOT_SELECTED,
        help_text='Whether the document was selected for the initial folder analysis flow.',
    )
    initial_analysis_reason = models.TextField(blank=True, null=True)
    extraction_mode = models.CharField(
        max_length=40,
        choices=ExtractionMode.choices,
        blank=True,
        null=True,
    )
    transcription_status = models.CharField(
        max_length=20,
        choices=TranscriptionStatus.choices,
        default=TranscriptionStatus.PENDING,
    )
    chunking_status = models.CharField(
        max_length=20,
        choices=ChunkingStatus.choices,
        default=ChunkingStatus.NOT_CHUNKED,
    )
    error_message = models.TextField(blank=True, null=True)
    last_transcribed_at = models.DateTimeField(blank=True, null=True)
    last_chunked_at = models.DateTimeField(blank=True, null=True)
    created_at = models.DateTimeField(auto_now_add=True)
    uploaded_by = models.ForeignKey(
        'accounts.Profile',
        on_delete=models.SET_NULL,
        null=True,
        blank=True
    )

    class Meta:
        db_table = 'deal_document'
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.document_type}: {self.title}"


class VentureIntelligenceCompanyProfile(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    cin = models.CharField(max_length=21, unique=True, null=True, blank=True, db_index=True)
    name = models.TextField()
    registered_name = models.TextField(null=True, blank=True)
    website = models.TextField(null=True, blank=True)
    industry = models.TextField(null=True, blank=True)
    sector = models.TextField(null=True, blank=True)
    email = models.TextField(null=True, blank=True)
    year_founded = models.CharField(max_length=10, null=True, blank=True)
    city = models.TextField(null=True, blank=True)
    total_funding = models.TextField(null=True, blank=True)

    # New Location & Contact fields
    state = models.TextField(null=True, blank=True)
    region = models.TextField(null=True, blank=True)
    country = models.TextField(null=True, blank=True)
    pincode = models.CharField(max_length=20, null=True, blank=True)
    telephone = models.TextField(null=True, blank=True)
    phone = models.TextField(null=True, blank=True)
    linkedin = models.TextField(null=True, blank=True)

    # New Profile & Status fields
    tags = models.TextField(null=True, blank=True)
    listing_status = models.TextField(null=True, blank=True)
    additional_info = models.TextField(null=True, blank=True)
    short_name = models.TextField(null=True, blank=True)
    previous_name = models.TextField(null=True, blank=True)
    full_name = models.TextField(null=True, blank=True)
    business_description = models.TextField(null=True, blank=True)
    transacted_status = models.CharField(max_length=100, null=True, blank=True)
    incorp_year = models.IntegerField(null=True, blank=True)
    company_status = models.CharField(max_length=100, null=True, blank=True)
    address = models.TextField(null=True, blank=True)
    address_line2 = models.TextField(null=True, blank=True)
    contact_name = models.TextField(null=True, blank=True)
    contact_designation = models.TextField(null=True, blank=True)
    auditor_name = models.TextField(null=True, blank=True)

    # New Shareholding & Tech fields
    shp_year = models.IntegerField(null=True, blank=True)
    shp_promoter = models.FloatField(null=True, blank=True)
    shp_non_promoter = models.FloatField(null=True, blank=True)
    is_xbrl = models.BooleanField(null=True, blank=True)

    # Public-market enrichment fields. These are populated by Screener-backed
    # research for listed competitors while preserving the existing relation UI.
    data_source = models.CharField(max_length=40, default='venture_intelligence', db_index=True)
    company_type = models.CharField(max_length=40, default='private', db_index=True)
    exchange = models.CharField(max_length=40, null=True, blank=True)
    ticker = models.CharField(max_length=40, null=True, blank=True, db_index=True)
    screener_url = models.URLField(max_length=500, null=True, blank=True)
    market_cap = models.TextField(null=True, blank=True)
    public_market_snapshot = models.JSONField(default=dict, blank=True)

    raw_profile_json = models.JSONField(default=dict, blank=True, help_text="Full raw JSON response from VI")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = 'vi_company_profile'
        verbose_name = 'VI Company Profile'
        verbose_name_plural = 'VI Company Profiles'

    def __str__(self):
        return f"{self.name} ({self.cin or 'No CIN'})"


class VentureIntelligenceExecutive(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    company_profile = models.ForeignKey(
        VentureIntelligenceCompanyProfile,
        on_delete=models.CASCADE,
        related_name='executives'
    )
    name = models.TextField()
    designation = models.TextField(null=True, blank=True)
    belongs_to_firm_name = models.TextField(null=True, blank=True)
    role_type = models.CharField(
        max_length=20,
        choices=[('management', 'Management'), ('board', 'Board')],
        default='management'
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'vi_executive'
        verbose_name = 'VI Executive'
        verbose_name_plural = 'VI Executives'

    def __str__(self):
        return f"{self.name} - {self.designation} ({self.role_type})"


class VentureIntelligencePEInvestment(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    company_profile = models.ForeignKey(
        VentureIntelligenceCompanyProfile,
        on_delete=models.CASCADE,
        related_name='pe_investments'
    )
    round = models.TextField(null=True, blank=True)
    deal_date = models.TextField(null=True, blank=True)
    amount = models.TextField(null=True, blank=True)
    amount_inr = models.TextField(null=True, blank=True)
    investors = models.JSONField(default=list, blank=True)
    exit_status = models.TextField(null=True, blank=True)
    company_valuation_post_money = models.TextField(null=True, blank=True)
    revenue_multiple_post_money = models.TextField(null=True, blank=True)
    is_vc = models.TextField(null=True, blank=True)
    is_amount_hide = models.BooleanField(null=True, blank=True)
    is_debt_deal = models.BooleanField(null=True, blank=True)
    is_agg_hide = models.BooleanField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'vi_pe_investment'
        ordering = ['-deal_date']


class VentureIntelligenceAngelInvestment(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    company_profile = models.ForeignKey(
        VentureIntelligenceCompanyProfile,
        on_delete=models.CASCADE,
        related_name='angel_investments'
    )
    date = models.TextField(null=True, blank=True)
    investors = models.JSONField(default=list, blank=True)
    is_exited = models.BooleanField(null=True, blank=True)
    is_agg_hide = models.BooleanField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'vi_angel_investment'
        ordering = ['-date']


class VentureIntelligenceIncubationInvestment(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    company_profile = models.ForeignKey(
        VentureIntelligenceCompanyProfile,
        on_delete=models.CASCADE,
        related_name='incubation_investments'
    )
    date = models.TextField(null=True, blank=True)
    status = models.TextField(null=True, blank=True)
    incubator = models.TextField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'vi_incubation_investment'
        ordering = ['-date']


class VentureIntelligencePEExit(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    company_profile = models.ForeignKey(
        VentureIntelligenceCompanyProfile,
        on_delete=models.CASCADE,
        related_name='pe_exits'
    )
    deal_type = models.TextField(null=True, blank=True)
    date = models.TextField(null=True, blank=True)
    exit_investors = models.JSONField(default=list, blank=True)
    amount = models.TextField(null=True, blank=True)
    exit_status = models.TextField(null=True, blank=True)
    valuation = models.TextField(null=True, blank=True)
    revenue_multiple = models.TextField(null=True, blank=True)
    is_vc = models.BooleanField(null=True, blank=True)
    is_hide_amount = models.BooleanField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'vi_pe_exit'
        ordering = ['-date']


class VentureIntelligencePEIPO(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    company_profile = models.ForeignKey(
        VentureIntelligenceCompanyProfile,
        on_delete=models.CASCADE,
        related_name='pe_ipos'
    )
    date = models.TextField(null=True, blank=True)
    ipo_investors = models.JSONField(default=list, blank=True)
    ipo_size = models.TextField(null=True, blank=True)
    is_investor_sale = models.BooleanField(null=True, blank=True)
    ipo_valuation = models.TextField(null=True, blank=True)
    is_amount_hide = models.BooleanField(null=True, blank=True)
    is_vc = models.BooleanField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'vi_pe_ipo'
        ordering = ['-date']


class VentureIntelligenceMergerAcquisition(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    company_profile = models.ForeignKey(
        VentureIntelligenceCompanyProfile,
        on_delete=models.CASCADE,
        related_name='mergers_acquisitions'
    )
    company = models.TextField(null=True, blank=True)
    date = models.TextField(null=True, blank=True)
    amount = models.TextField(null=True, blank=True)
    acquirer = models.TextField(null=True, blank=True)
    company_valuation = models.TextField(null=True, blank=True)
    company_valuation_post = models.TextField(null=True, blank=True)
    revenue_multiple = models.TextField(null=True, blank=True)
    revenue_multiple_post = models.TextField(null=True, blank=True)
    is_hide_amount = models.BooleanField(null=True, blank=True)
    is_asset_sale = models.BooleanField(null=True, blank=True)
    is_minority_deal = models.BooleanField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'vi_merger_acquisition'
        ordering = ['-date']


class VentureIntelligenceEpfoData(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    company_profile = models.ForeignKey(
        VentureIntelligenceCompanyProfile,
        on_delete=models.CASCADE,
        related_name='epfo_data'
    )
    qrtr = models.TextField(null=True, blank=True)
    employees = models.IntegerField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'vi_epfo_data'
        ordering = ['-qrtr']


class VentureIntelligenceSimilarCompany(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    company_profile = models.ForeignKey(
        VentureIntelligenceCompanyProfile,
        on_delete=models.CASCADE,
        related_name='similar_companies'
    )
    name = models.TextField()
    cin = models.CharField(max_length=21, null=True, blank=True, db_index=True)
    sector = models.TextField(null=True, blank=True)
    total_funding = models.TextField(null=True, blank=True)
    latest_investment = models.JSONField(default=dict, blank=True)
    city = models.TextField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'vi_similar_company'
        ordering = ['name']


class VentureIntelligenceStatementType(models.TextChoices):
    PROFIT_LOSS = 'profit_loss', 'Profit & Loss'
    BALANCE_SHEET = 'balance_sheet', 'Balance Sheet'
    CASH_FLOW = 'cash_flow', 'Cash Flow'
    SCREENER_ANNUAL = 'screener_annual', 'Screener Annual'
    SCREENER_QUARTERLY = 'screener_quarterly', 'Screener Quarterly'


class VentureIntelligenceFinancialStatement(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    company_profile = models.ForeignKey(
        VentureIntelligenceCompanyProfile,
        on_delete=models.CASCADE,
        related_name='financial_statements'
    )
    statement_type = models.CharField(
        max_length=40,
        choices=VentureIntelligenceStatementType.choices
    )
    fy = models.CharField(max_length=20, db_index=True)  # e.g., "FY23", "2023"
    fin_type = models.CharField(max_length=50, default="Standalone")  # Standalone or Consolidated
    data = models.JSONField(default=dict, help_text="Structured row key-value data")
    data_source = models.CharField(max_length=40, default="venture_intelligence", db_index=True)
    provenance = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'vi_financial_statement'
        unique_together = ('company_profile', 'statement_type', 'fy', 'fin_type')
        ordering = ['-fy', 'statement_type']

    def __str__(self):
        return f"{self.company_profile.name} - {self.statement_type} - {self.fy} ({self.fin_type})"


class VentureIntelligenceRelationType(models.TextChoices):
    TARGET = 'target', 'Target Company'
    COMPETITOR = 'competitor', 'Competitor Company'


class VentureIntelligenceCompanyRelation(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    deal = models.ForeignKey(
        Deal,
        on_delete=models.CASCADE,
        related_name='vi_relations'
    )
    company_profile = models.ForeignKey(
        VentureIntelligenceCompanyProfile,
        on_delete=models.CASCADE,
        related_name='deal_relations'
    )
    relation_type = models.CharField(
        max_length=20,
        choices=VentureIntelligenceRelationType.choices,
        default=VentureIntelligenceRelationType.TARGET
    )
    notes = models.TextField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'vi_company_relation'
        unique_together = ('deal', 'company_profile')
        verbose_name = 'VI Company Relation'
        verbose_name_plural = 'VI Company Relations'

    def __str__(self):
        return f"{self.deal.title} -> {self.company_profile.name} ({self.relation_type})"


class SectorResearchSourceRule(models.Model):
    """Admin-managed publisher policy used by sector research discovery."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    name = models.CharField(max_length=255)
    domain = models.CharField(max_length=255, unique=True)
    is_preferred = models.BooleanField(default=True)
    is_active = models.BooleanField(default=True)
    query_templates = models.JSONField(default=list, blank=True)
    rationale = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "sector_research_source_rule"
        ordering = ["name", "domain"]


class SectorResearchDiscoveryRun(models.Model):
    class Status(models.TextChoices):
        QUEUED = "QUEUED", "Queued"
        RUNNING = "RUNNING", "Running"
        COMPLETED = "COMPLETED", "Completed"
        PARTIAL = "PARTIAL", "Partially completed"
        FAILED = "FAILED", "Failed"

    class Trigger(models.TextChoices):
        AUTO_CREATE = "AUTO_CREATE", "Deal created"
        AUTO_CONTEXT_CHANGE = "AUTO_CONTEXT_CHANGE", "Deal context changed"
        MANUAL = "MANUAL", "Manual refresh"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    deal = models.ForeignKey(
        Deal,
        on_delete=models.CASCADE,
        related_name="research_discovery_runs",
    )
    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.QUEUED,
        db_index=True,
    )
    trigger = models.CharField(
        max_length=30,
        choices=Trigger.choices,
        default=Trigger.MANUAL,
    )
    context_hash = models.CharField(max_length=64, db_index=True)
    celery_task_id = models.CharField(max_length=255, blank=True)
    audit_log_id = models.UUIDField(null=True, blank=True)
    queries = models.JSONField(default=list, blank=True)
    error = models.TextField(blank=True)
    requested_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="sector_research_discovery_runs",
    )
    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "sector_research_discovery_run"
        ordering = ["-created_at"]
        indexes = [
            models.Index(fields=["deal", "-created_at"]),
            models.Index(fields=["deal", "context_hash", "status"]),
        ]


class SectorResearchRecommendation(models.Model):
    class DocumentType(models.TextChoices):
        INDUSTRY_REPORT = "INDUSTRY_REPORT", "Industry report"
        ANNUAL_REPORT = "ANNUAL_REPORT", "Annual report"
        STATUTORY_FILING = "STATUTORY_FILING", "Statutory filing"
        BROKERAGE_RESEARCH = "BROKERAGE_RESEARCH", "Brokerage research"
        OTHER_RESEARCH = "OTHER_RESEARCH", "Other research"

    class Accessibility(models.TextChoices):
        AVAILABLE = "AVAILABLE", "Available"
        RESTRICTED = "RESTRICTED", "Restricted"
        UNAVAILABLE = "UNAVAILABLE", "Unavailable"
        UNVERIFIED = "UNVERIFIED", "Unverified"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    deal = models.ForeignKey(
        Deal,
        on_delete=models.CASCADE,
        related_name="research_recommendations",
    )
    run = models.ForeignKey(
        SectorResearchDiscoveryRun,
        on_delete=models.CASCADE,
        related_name="recommendations",
    )
    canonical_url = models.URLField(max_length=2000)
    url = models.URLField(max_length=2000)
    title = models.CharField(max_length=500)
    publisher = models.CharField(max_length=255, blank=True)
    publisher_domain = models.CharField(max_length=255, blank=True, db_index=True)
    publication_date = models.DateField(null=True, blank=True)
    document_type = models.CharField(
        max_length=30,
        choices=DocumentType.choices,
        default=DocumentType.OTHER_RESEARCH,
        db_index=True,
    )
    reason = models.TextField(blank=True)
    snippet = models.TextField(blank=True)
    source_query = models.TextField(blank=True)
    accessibility = models.CharField(
        max_length=20,
        choices=Accessibility.choices,
        default=Accessibility.UNVERIFIED,
        db_index=True,
    )
    content_type = models.CharField(max_length=255, blank=True)
    preferred_source = models.BooleanField(default=False)
    relevance_score = models.FloatField(default=0)
    credibility_score = models.FloatField(default=0)
    freshness_score = models.FloatField(default=0)
    accessibility_score = models.FloatField(default=0)
    total_score = models.FloatField(default=0, db_index=True)
    score_explanation = models.JSONField(default=dict, blank=True)
    retrieved_at = models.DateTimeField()
    last_verified_at = models.DateTimeField()
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "sector_research_recommendation"
        ordering = ["-total_score", "-publication_date", "title"]
        constraints = [
            models.UniqueConstraint(
                fields=["deal", "canonical_url"],
                name="unique_research_recommendation_per_deal_url",
            ),
        ]
        indexes = [
            models.Index(fields=["deal", "-total_score"]),
            models.Index(fields=["deal", "document_type"]),
        ]


class SectorResearchAcquisition(models.Model):
    class Status(models.TextChoices):
        QUEUED = "QUEUED", "Queued"
        DOWNLOADING = "DOWNLOADING", "Downloading"
        ATTACHED = "ATTACHED", "Attached"
        EXTRACTING = "EXTRACTING", "Extracting"
        COMPLETED = "COMPLETED", "Completed"
        PARTIAL = "PARTIAL", "Partially completed"
        FAILED = "FAILED", "Failed"
        CANCELLED = "CANCELLED", "Cancelled"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    deal = models.ForeignKey(Deal, on_delete=models.CASCADE, related_name="research_acquisitions")
    recommendation = models.OneToOneField(
        SectorResearchRecommendation,
        on_delete=models.PROTECT,
        related_name="acquisition",
    )
    status = models.CharField(max_length=20, choices=Status.choices, default=Status.QUEUED, db_index=True)
    approved_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        related_name="approved_research_acquisitions",
    )
    audit_log = models.ForeignKey(
        'ai_orchestrator.AIAuditLog',
        on_delete=models.SET_NULL,
        null=True,
        related_name="research_acquisitions",
    )
    document = models.ForeignKey(
        DealDocument,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="research_acquisitions",
    )
    source_url = models.URLField(max_length=2000)
    final_url = models.URLField(max_length=2000, blank=True)
    content_type = models.CharField(max_length=255, blank=True)
    content_length = models.PositiveBigIntegerField(default=0)
    checksum_sha256 = models.CharField(max_length=64, blank=True, db_index=True)
    access_evidence = models.JSONField(default=dict, blank=True)
    citations = models.JSONField(default=list, blank=True)
    error_code = models.CharField(max_length=100, blank=True)
    error_detail = models.TextField(blank=True)
    celery_task_id = models.CharField(max_length=255, blank=True)
    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "sector_research_acquisition"
        ordering = ["-created_at"]
        indexes = [models.Index(fields=["deal", "status"])]


class FinancialExtractionRun(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    deal = models.ForeignKey(Deal, on_delete=models.CASCADE, related_name='financial_extraction_runs')
    document = models.ForeignKey(DealDocument, on_delete=models.PROTECT, related_name='financial_extraction_runs')
    source_hash = models.CharField(max_length=64)
    contract = models.CharField(max_length=80)
    state = models.CharField(max_length=20)
    inventory = models.JSONField(default=list)
    issues = models.JSONField(default=list)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=['deal', 'document', 'source_hash', 'contract'], name='financial_run_source_unique')]


class FinancialFact(models.Model):
    id = models.CharField(primary_key=True, max_length=64)
    run = models.ForeignKey(FinancialExtractionRun, on_delete=models.PROTECT, related_name='facts')
    payload = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)


class FinancialSnapshot(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    deal = models.ForeignKey(Deal, on_delete=models.CASCADE, related_name='financial_snapshots')
    fingerprint = models.CharField(max_length=64)
    source_fingerprint = models.CharField(max_length=64)
    payload = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=['deal', 'fingerprint'], name='financial_snapshot_unique')]
        ordering = ['-created_at']


class FinancialReportRevision(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    deal = models.ForeignKey(Deal, on_delete=models.CASCADE, related_name='financial_report_revisions')
    analysis = models.ForeignKey(DealAnalysis, null=True, on_delete=models.PROTECT)
    actor = models.ForeignKey(settings.AUTH_USER_MODEL, null=True, on_delete=models.SET_NULL)
    before_hash = models.CharField(max_length=64)
    after_hash = models.CharField(max_length=64)
    before_report = models.TextField()
    after_report = models.TextField()
    snapshot = models.ForeignKey(FinancialSnapshot, null=True, on_delete=models.PROTECT)
    validation = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)


class FinancialFactReview(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    deal = models.ForeignKey(Deal, on_delete=models.CASCADE, related_name='financial_fact_reviews')
    fact = models.ForeignKey(FinancialFact, on_delete=models.PROTECT, related_name='reviews')
    actor = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.PROTECT)
    mapping = models.JSONField(default=dict)
    reason = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)
