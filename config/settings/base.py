"""
Base settings for Django project.
"""
from pathlib import Path
from decouple import config, Csv
import os
import dj_database_url
from ai_orchestrator.services.inference_target import apply_inference_target

AI_INFERENCE_TARGET = apply_inference_target(lambda key, default: config(key, default=default))

# Build paths inside the project like this: BASE_DIR / 'subdir'.
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# SECURITY WARNING: keep the secret key used in production secret!
SECRET_KEY = config('SECRET_KEY', default='django-insecure-change-me-in-production')

# Application definition
INSTALLED_APPS = [
    'daphne',
    'django.contrib.admin',
    'django.contrib.auth',
    'django.contrib.contenttypes',
    'django.contrib.sessions',
    'django.contrib.messages',
    'django.contrib.staticfiles',
    'django.contrib.postgres',
    
    # Third party
    'rest_framework',
    'rest_framework_simplejwt',
    'drf_spectacular',
    'corsheaders',
    'django_extensions',
    'django_filters',
    'pgvector',
    'channels',
    
    # Local apps
    'accounts',
    'core',
    'banks',
    'contacts',
    'deals',
    'work_items',
    'meetings',
    'api_requests',
    'microsoft',
    'ai_orchestrator',
    'industry_knowledge',
]

ASGI_APPLICATION = 'config.asgi.application'

CHANNEL_LAYERS = {
    'default': {
        'BACKEND': 'channels_redis.core.RedisChannelLayer',
        'CONFIG': {
            "hosts": [{
                "address": config('REDIS_URL', default='redis://localhost:6379/0'),
                "socket_connect_timeout": config(
                    'CHANNEL_REDIS_CONNECT_TIMEOUT', default=5, cast=float,
                ),
                "socket_timeout": None,
                "health_check_interval": config(
                    'CHANNEL_REDIS_HEALTH_CHECK_INTERVAL', default=15, cast=int,
                ),
                "retry_on_timeout": True,
            }],
            "capacity": 1000,
            "expiry": 60,
        },
    },
}

def _csv_list(value: str):
    items = [s.strip() for s in (value or "").split(",") if s.strip()]
    return items

def _allowed_hosts(value: str):
    hosts = _csv_list(value)
    # If ALLOWED_HOSTS is missing/empty, do not brick deploy healthchecks.
    return hosts or ["*"]

MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    # WhiteNoise for static files in production
    'whitenoise.middleware.WhiteNoiseMiddleware',
    'corsheaders.middleware.CorsMiddleware',
    'django.contrib.sessions.middleware.SessionMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.auth.middleware.AuthenticationMiddleware',
    'django.contrib.messages.middleware.MessageMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
]

ROOT_URLCONF = 'config.urls'

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.debug',
                'django.template.context_processors.request',
                'django.contrib.auth.context_processors.auth',
                'django.contrib.messages.context_processors.messages',
            ],
        },
    },
]

WSGI_APPLICATION = 'config.wsgi.application'

# Password validation
AUTH_PASSWORD_VALIDATORS = [
    {
        'NAME': 'django.contrib.auth.password_validation.UserAttributeSimilarityValidator',
    },
    {
        'NAME': 'django.contrib.auth.password_validation.MinimumLengthValidator',
    },
    {
        'NAME': 'django.contrib.auth.password_validation.CommonPasswordValidator',
    },
    {
        'NAME': 'django.contrib.auth.password_validation.NumericPasswordValidator',
    },
]

# Internationalization
LANGUAGE_CODE = 'en-us'
TIME_ZONE = 'UTC'
USE_I18N = True
USE_TZ = True

# Static files (CSS, JavaScript, Images)
# Django and admin expect STATIC_URL to start and end with a slash (e.g. "/static/").
# Using "static/" breaks admin CSS because URLs become relative to the current path.
STATIC_URL = '/static/'
STATIC_ROOT = BASE_DIR / 'staticfiles'
STATICFILES_STORAGE = 'whitenoise.storage.CompressedManifestStaticFilesStorage'

# Avoid runtime warnings if STATIC_ROOT doesn't exist yet (e.g., first boot on Railway).
os.makedirs(STATIC_ROOT, exist_ok=True)

MEDIA_URL = '/media/'
MEDIA_ROOT = BASE_DIR / 'media'

# Default primary key field type
DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'

# Custom User Model (if needed - using Django's default for now)
# AUTH_USER_MODEL = 'accounts.User'

# REST Framework Configuration
REST_FRAMEWORK = {
    'DEFAULT_AUTHENTICATION_CLASSES': (
        'rest_framework_simplejwt.authentication.JWTAuthentication',
    ),
    'DEFAULT_PERMISSION_CLASSES': (
        'rest_framework.permissions.IsAuthenticated',
    ),
    'DEFAULT_PAGINATION_CLASS': 'rest_framework.pagination.PageNumberPagination',
    'PAGE_SIZE': 20,
    'PAGE_SIZE_QUERY_PARAM': 'page_size',
    'MAX_PAGE_SIZE': 100,
    'DEFAULT_FILTER_BACKENDS': (
        'rest_framework.filters.SearchFilter',
        'rest_framework.filters.OrderingFilter',
    ),
    'DEFAULT_SCHEMA_CLASS': 'drf_spectacular.openapi.AutoSchema',
}

# JWT Settings
from datetime import timedelta

SIMPLE_JWT = {
    'ACCESS_TOKEN_LIFETIME': timedelta(days=7),
    'REFRESH_TOKEN_LIFETIME': timedelta(days=14),
    'ROTATE_REFRESH_TOKENS': True,
    'BLACKLIST_AFTER_ROTATION': True,
    'UPDATE_LAST_LOGIN': True,
    'ALGORITHM': 'HS256',
    'SIGNING_KEY': SECRET_KEY,
    'AUTH_HEADER_TYPES': ('Bearer',),
    'AUTH_HEADER_NAME': 'HTTP_AUTHORIZATION',
    'USER_ID_FIELD': 'id',
    'USER_ID_CLAIM': 'user_id',
    'AUTH_TOKEN_CLASSES': ('rest_framework_simplejwt.tokens.AccessToken',),
    'TOKEN_TYPE_CLAIM': 'token_type',
}

# drf-spectacular Settings (Swagger/OpenAPI)
SPECTACULAR_SETTINGS = {
    'TITLE': 'Indian Alt API',
    'DESCRIPTION': 'API documentation for Indian Alt investment management system',
    'VERSION': '1.0.0',
    'SERVE_INCLUDE_SCHEMA': False,
    'COMPONENT_SPLIT_REQUEST': True,
    'SCHEMA_PATH_PREFIX': '/api/',
}

# Celery Configuration
# Prefer Railway Redis when REDIS_URL is present, while still allowing explicit Celery overrides.
REDIS_URL = config('REDIS_URL', default='redis://localhost:6379/0')
CELERY_BROKER_URL = config('CELERY_BROKER_URL', default=REDIS_URL)
CELERY_RESULT_BACKEND = config('CELERY_RESULT_BACKEND', default=REDIS_URL)
CELERY_ACCEPT_CONTENT = ['json']
CELERY_TASK_SERIALIZER = 'json'
CELERY_RESULT_SERIALIZER = 'json'
CELERY_TIMEZONE = TIME_ZONE
CELERY_TASK_TRACK_STARTED = True
CELERY_TASK_TIME_LIMIT = 30 * 60  # 30 minutes
CELERY_WORKER_PREFETCH_MULTIPLIER = config('CELERY_WORKER_PREFETCH_MULTIPLIER', default=1, cast=int)
CELERY_TASK_ACKS_LATE = config('CELERY_TASK_ACKS_LATE', default=True, cast=bool)
CELERY_TASK_REJECT_ON_WORKER_LOST = config('CELERY_TASK_REJECT_ON_WORKER_LOST', default=True, cast=bool)
CELERY_WORKER_CANCEL_LONG_RUNNING_TASKS_ON_CONNECTION_LOSS = config(
    'CELERY_WORKER_CANCEL_LONG_RUNNING_TASKS_ON_CONNECTION_LOSS', default=True, cast=bool,
)
# A multi-file chord and its successful checkpoints can live for days. Broker
# delivery visibility must exceed the longest document execution, and chord
# results must survive while later documents wait for the single worker.
CELERY_VISIBILITY_TIMEOUT = config('CELERY_VISIBILITY_TIMEOUT', default=7 * 24 * 3600, cast=int)
CELERY_BROKER_TRANSPORT_OPTIONS = {'visibility_timeout': CELERY_VISIBILITY_TIMEOUT}
CELERY_RESULT_BACKEND_TRANSPORT_OPTIONS = {'visibility_timeout': CELERY_VISIBILITY_TIMEOUT}
CELERY_RESULT_EXPIRES = config('CELERY_RESULT_EXPIRES', default=30 * 24 * 3600, cast=int)
CELERY_WORKER_MAX_TASKS_PER_CHILD = config('CELERY_WORKER_MAX_TASKS_PER_CHILD', default=25, cast=int)
CELERY_IMPORTS = (
    'ai_orchestrator.tasks',
    'deals.tasks',
    'microsoft.tasks',
    'industry_knowledge.tasks',
)

CELERY_BEAT_SCHEDULE = {
    'reconcile-durable-vdr-queue': {
        'task': 'deals.tasks.reconcile_vdr_queue',
        'schedule': 30,
        # A solo worker may be inside a long model call. Never replay a stack
        # of obsolete health checks after it becomes available again.
        'options': {'queue': 'vdr_control', 'expires': 25},
    },
    'reconcile-email-evidence-every-minute': {
        'task': 'microsoft.tasks.reconcile_email_evidence',
        'schedule': 60,
        'options': {'expires': 55},
    },
    'ingest-industry-news-every-six-hours': {
        'task': 'industry_knowledge.tasks.ingest_industry_news',
        'schedule': 6 * 60 * 60,
    },
}

# Cache Configuration
CACHES = {
    "default": {
        "BACKEND": "django_redis.cache.RedisCache",
        "LOCATION": REDIS_URL,
        "OPTIONS": {
            "CLIENT_CLASS": "django_redis.client.DefaultClient",
            "IGNORE_EXCEPTIONS": True,
        }
    }
}
DJANGO_REDIS_IGNORE_EXCEPTIONS = True


CELERY_TASK_ROUTES = {
    'ai_orchestrator.tasks.generate_chat_response_async': {'queue': 'high_priority'},
    'deals.tasks.analyze_folder_async': {'queue': 'high_priority'},
    'deals.tasks.preflight_selection_async': {'queue': 'high_priority'},
    'deals.tasks.analyze_selection_async': {'queue': 'high_priority'},
    'deals.tasks.analyze_additional_documents_async': {'queue': 'high_priority'},
    'deals.tasks.fetch_competitors_async_task': {'queue': 'high_priority'},
    'microsoft.tasks.ingest_email_evidence': {'queue': 'email_priority'},
    'deals.tasks.process_deal_folder_background': {'queue': 'low_priority'},
    'deals.tasks.process_single_document_async': {'queue': 'low_priority'},
    'deals.tasks.finalize_folder_background': {'queue': 'low_priority'},
    'deals.tasks.coordinate_vdr_queue': {'queue': 'vdr_control'},
    'deals.tasks.reconcile_vdr_queue': {'queue': 'vdr_control'},
    'deals.tasks.process_vdr_report_section': {'queue': 'vdr_work'},
    'deals.tasks.vdr_unit_completed': {'queue': 'vdr_control'},
    # OneDrive count refreshes are network and database work. Keep them off the
    # single-slot inference worker so a full portfolio scan cannot delay AI.
    'deals.tasks.rescan_linked_deal_folder_async': {'queue': 'folder_scan'},
    'deals.tasks.prepare_linked_folder_vdr_async': {'queue': 'folder_scan'},
    'microsoft.tasks.analyze_email_async': {'queue': 'low_priority'},
}
CELERY_TASK_DEFAULT_QUEUE = 'default'
CELERY_WORKER_SOFT_SHUTDOWN_TIMEOUT = config('CELERY_WORKER_SOFT_SHUTDOWN_TIMEOUT', default=60, cast=float)
CELERY_WORKER_ENABLE_SOFT_SHUTDOWN_ON_IDLE = True

# Total Local AI window, including prompt, template reserve, and completion.
CHAT_MODEL_CONTEXT_TOKENS = config('CHAT_MODEL_CONTEXT_TOKENS', default=65536, cast=int)
AI_PIPELINE_INPUT_TOKENS = config('AI_PIPELINE_INPUT_TOKENS', default=229376, cast=int)

# Enable unified email processing and evidence extraction.
EMAIL_INGESTION_ENABLED = config('EMAIL_INGESTION_ENABLED', default=True, cast=bool)
EMAIL_DECISION_TIMEOUT = config('EMAIL_DECISION_TIMEOUT', default=300, cast=int)
EMAIL_SYNTHESIS_MAX_TOKENS = config('EMAIL_SYNTHESIS_MAX_TOKENS', default=16384, cast=int)
EMAIL_REPORT_SECTION_MAX_TOKENS = config('EMAIL_REPORT_SECTION_MAX_TOKENS', default=8192, cast=int)
EMAIL_REPORT_SECTION_TIMEOUT = config('EMAIL_REPORT_SECTION_TIMEOUT', default=1800, cast=int)
EMAIL_REPORT_SECTION_CACHE_TTL = config('EMAIL_REPORT_SECTION_CACHE_TTL', default=604800, cast=int)
EMAIL_INTERACTIVE_YIELD_RETRY_SECONDS = config(
    'EMAIL_INTERACTIVE_YIELD_RETRY_SECONDS', default=5, cast=int,
)
# Leave room inside the 65K model window for JSON escaping and the serialized
# chat envelope. Spreadsheet tabs and newlines can add thousands of estimated
# tokens after the prompt-only budget check.
VDR_ARTIFACT_SEGMENT_INPUT_TOKENS = config('VDR_ARTIFACT_SEGMENT_INPUT_TOKENS', default=14336, cast=int)
VDR_ARTIFACT_SEGMENT_SOURCE_TOKENS = config('VDR_ARTIFACT_SEGMENT_SOURCE_TOKENS', default=10000, cast=int)
VDR_ARTIFACT_SEGMENT_OVERLAP_TOKENS = config('VDR_ARTIFACT_SEGMENT_OVERLAP_TOKENS', default=768, cast=int)
VDR_ARTIFACT_SEGMENT_MAX_TOKENS = config('VDR_ARTIFACT_SEGMENT_MAX_TOKENS', default=32768, cast=int)
VDR_ARTIFACT_SPREADSHEET_SOURCE_TOKENS = config('VDR_ARTIFACT_SPREADSHEET_SOURCE_TOKENS', default=6000, cast=int)
VDR_ARTIFACT_SPREADSHEET_MAX_TOKENS = config('VDR_ARTIFACT_SPREADSHEET_MAX_TOKENS', default=16384, cast=int)
VDR_ARTIFACT_SEGMENT_WORKERS = config('VDR_ARTIFACT_SEGMENT_WORKERS', default=1, cast=int)
VDR_ARTIFACT_SEGMENT_TIMEOUT = config('VDR_ARTIFACT_SEGMENT_TIMEOUT', default=1800, cast=int)
VDR_ARTIFACT_CACHE_TTL = config('VDR_ARTIFACT_CACHE_TTL', default=2592000, cast=int)
VDR_DOCUMENT_TASK_SOFT_TIME_LIMIT = config('VDR_DOCUMENT_TASK_SOFT_TIME_LIMIT', default=0, cast=int)
VDR_DOCUMENT_TASK_TIME_LIMIT = config('VDR_DOCUMENT_TASK_TIME_LIMIT', default=0, cast=int)
# Opt in only after a scoped replay on the deployment's own evidence.
RAG_LEXICAL_RESCUE = config("RAG_LEXICAL_RESCUE", default=True, cast=bool)
RAG_BM25_ENABLED = config("RAG_BM25_ENABLED", default=False, cast=bool)
VDR_REPORT_RERANK_DEPTH = config("VDR_REPORT_RERANK_DEPTH", default=0, cast=int)
VDR_REPORT_SECTION_CANDIDATES = config('VDR_REPORT_SECTION_CANDIDATES', default=320, cast=int)
VDR_REPORT_SECTION_MAX_CHUNKS = config('VDR_REPORT_SECTION_MAX_CHUNKS', default=240, cast=int)
VDR_REPORT_SECTION_MIN_CHUNKS_PER_DOCUMENT = config('VDR_REPORT_SECTION_MIN_CHUNKS_PER_DOCUMENT', default=8, cast=int)
# Retrieved evidence uses about 36k tokens. Instructions and deal fields bring the
# complete section input near 40k, leaving 16k for output inside the 65k window.
VDR_REPORT_SECTION_EVIDENCE_TOKENS = config('VDR_REPORT_SECTION_EVIDENCE_TOKENS', default=36000, cast=int)
VDR_REPORT_SECTION_INPUT_TOKENS = config('VDR_REPORT_SECTION_INPUT_TOKENS', default=40960, cast=int)
VDR_REPORT_SECTION_MAX_TOKENS = config('VDR_REPORT_SECTION_MAX_TOKENS', default=16384, cast=int)
VDR_REPORT_SECTION_MIN_WORDS = config('VDR_REPORT_SECTION_MIN_WORDS', default=900, cast=int)
VDR_REPORT_SECTION_TARGET_WORDS = config('VDR_REPORT_SECTION_TARGET_WORDS', default=2500, cast=int)
VDR_DURABLE_QUEUE_ENABLED = config('VDR_DURABLE_QUEUE_ENABLED', default=False, cast=bool)
VDR_MAX_RECOVERIES = config('VDR_MAX_RECOVERIES', default=3, cast=int)
VDR_STALE_SECONDS = config('VDR_STALE_SECONDS', default=300, cast=int)
VDR_DEPLOYMENT_HANDOFF_SECONDS = config('VDR_DEPLOYMENT_HANDOFF_SECONDS', default=90, cast=int)
VDR_HARD_STALE_SECONDS = config('VDR_HARD_STALE_SECONDS', default=1800, cast=int)
VDR_WORKER_HEARTBEAT_SECONDS = config('VDR_WORKER_HEARTBEAT_SECONDS', default=30, cast=int)
VDR_WORKER_HEARTBEAT_TTL = config('VDR_WORKER_HEARTBEAT_TTL', default=90, cast=int)
VDR_INTERACTIVE_YIELD_RETRY_SECONDS = config(
    'VDR_INTERACTIVE_YIELD_RETRY_SECONDS', default=5, cast=int,
)
VDR_INTERACTIVE_UNACKED_STALE_SECONDS = config(
    'VDR_INTERACTIVE_UNACKED_STALE_SECONDS', default=3600, cast=int,
)
EMAIL_EVIDENCE_ROOT = Path(config('EMAIL_EVIDENCE_ROOT', default=str(BASE_DIR / 'private_email_evidence')))
EMAIL_EVIDENCE_MAX_ATTACHMENT_BYTES = config('EMAIL_EVIDENCE_MAX_ATTACHMENT_BYTES', default=26214400, cast=int)

# CORS Settings
CORS_ALLOWED_ORIGINS = config(
    'CORS_ALLOWED_ORIGINS',
    default='http://localhost:3000,http://localhost:8000',
    cast=Csv()
)
CORS_ALLOW_CREDENTIALS = True

# Hosts
# Railway assigns the domain after first deploy, so default to '*' unless you set ALLOWED_HOSTS explicitly.
ALLOWED_HOSTS = config('ALLOWED_HOSTS', default='*', cast=_allowed_hosts)

# AI Orchestrator Settings
VLLM_BASE_URL = config('VLLM_BASE_URL', default='http://localhost:8000/v1')
VLLM_EMBEDDING_URL = config('VLLM_EMBEDDING_URL', default=VLLM_BASE_URL)
VLLM_API_KEY = config('VLLM_API_KEY', default='')
VLLM_TEXT_MODEL = config('VLLM_TEXT_MODEL', default='')
VLLM_PLANNER_MODEL = config('VLLM_PLANNER_MODEL', default=VLLM_TEXT_MODEL)
VLLM_EMBEDDING_MODEL = config('VLLM_EMBEDDING_MODEL', default='')
VLLM_CONNECT_TIMEOUT = config('VLLM_CONNECT_TIMEOUT', default=2, cast=float)
VLLM_READ_TIMEOUT = config('VLLM_READ_TIMEOUT', default=600, cast=int)
VLLM_STREAM_TIMEOUT = config('VLLM_STREAM_TIMEOUT', default=600, cast=int)
VLLM_PLANNER_TIMEOUT = config('VLLM_PLANNER_TIMEOUT', default=600, cast=int)
AI_INFERENCE_QUEUE_ENABLED = config('AI_INFERENCE_QUEUE_ENABLED', default=True, cast=bool)
# llama.cpp exposes /slots; vLLM uses the standard OpenAI transport.
AI_SLOT_TRANSPORT_ENABLED = config('AI_SLOT_TRANSPORT_ENABLED', default=True, cast=bool)
AI_INFERENCE_MAX_CONCURRENT_REQUESTS = config('AI_INFERENCE_MAX_CONCURRENT_REQUESTS', default=1, cast=int)
VDR_DURABLE_REPORT_CONCURRENCY = config('VDR_DURABLE_REPORT_CONCURRENCY', default=1, cast=int)
AI_INFERENCE_QUEUE_POLL_SECONDS = config('AI_INFERENCE_QUEUE_POLL_SECONDS', default=2.0, cast=float)
AI_INFERENCE_QUEUE_LEASE_TTL = config('AI_INFERENCE_QUEUE_LEASE_TTL', default=3600, cast=int)
AI_SLOT_POLL_SECONDS = config('AI_SLOT_POLL_SECONDS', default=1.0, cast=float)
AI_SLOT_RESPONSE_GRACE_SECONDS = config('AI_SLOT_RESPONSE_GRACE_SECONDS', default=60.0, cast=float)
AI_AUDIT_BROADCAST_TIMEOUT = config('AI_AUDIT_BROADCAST_TIMEOUT', default=3.0, cast=float)
SEARXNG_BASE_URL = config('SEARXNG_BASE_URL', default='http://localhost:8081').rstrip('/')
SEARXNG_TIMEOUT = config('SEARXNG_TIMEOUT', default=15, cast=float)
SEARXNG_MAX_RESULTS = config('SEARXNG_MAX_RESULTS', default=30, cast=int)
SEARXNG_SEARCH_WORKERS = config('SEARXNG_SEARCH_WORKERS', default=4, cast=int)
SEARXNG_CACHE_TTL = config('SEARXNG_CACHE_TTL', default=300, cast=int)
SEARXNG_ENGINES = config('SEARXNG_ENGINES', default='', cast=Csv())
SEARXNG_LANGUAGE = config('SEARXNG_LANGUAGE', default='en-IN')
SEARCH_QUERY_PLANNER_ENABLED = config('SEARCH_QUERY_PLANNER_ENABLED', default=True, cast=bool)
SEARCH_QUERY_PLANNER_TIMEOUT = config('SEARCH_QUERY_PLANNER_TIMEOUT', default=45, cast=int)
SEARXNG_PAGE_FETCH_LIMIT = config('SEARXNG_PAGE_FETCH_LIMIT', default=5, cast=int)
SEARXNG_PAGE_FETCH_WORKERS = config('SEARXNG_PAGE_FETCH_WORKERS', default=3, cast=int)
SEARXNG_PAGE_FETCH_TIMEOUT = config('SEARXNG_PAGE_FETCH_TIMEOUT', default=8, cast=float)
SEARXNG_PAGE_FETCH_MAX_BYTES = config('SEARXNG_PAGE_FETCH_MAX_BYTES', default=1000000, cast=int)
SEARXNG_PAGE_FETCH_MAX_CHARS = config('SEARXNG_PAGE_FETCH_MAX_CHARS', default=2500, cast=int)
SEARXNG_EVIDENCE_MAX_CHARS = config('SEARXNG_EVIDENCE_MAX_CHARS', default=18000, cast=int)
EMBEDDING_BASE_URL = config('EMBEDDING_BASE_URL', default=VLLM_EMBEDDING_URL).rstrip('/')
EMBEDDING_API_KEY = config('EMBEDDING_API_KEY', default=VLLM_API_KEY)
EMBEDDING_MODEL = config('EMBEDDING_MODEL', default=VLLM_EMBEDDING_MODEL)

EMBEDDING_TIMEOUT = config('EMBEDDING_TIMEOUT', default=30, cast=int)
RERANKER_BASE_URL = config('RERANKER_BASE_URL', default='').rstrip('/')
RERANKER_API_KEY = config('RERANKER_API_KEY', default='')
RERANKER_MODEL = config('RERANKER_MODEL', default='')
RERANKER_TIMEOUT = config('RERANKER_TIMEOUT', default=30, cast=int)
DOC_PROCESSOR_URL = config('DOC_PROCESSOR_URL', default='')
DOC_PROCESSOR_API_KEY = config('DOC_PROCESSOR_API_KEY', default='')
DOC_PROCESSOR_CONNECT_TIMEOUT = config('DOC_PROCESSOR_CONNECT_TIMEOUT', default=30, cast=float)
ALLOW_SHARED_MODEL_DOCUMENT_VISION = config('ALLOW_SHARED_MODEL_DOCUMENT_VISION', default=False, cast=bool)

# Anthropic Settings
ANTHROPIC_API_KEY = config('ANTHROPIC_API_KEY', default=config('CLAUDE_API_KEY', default=''))
CLAUDE_TEXT_MODEL = config('CLAUDE_TEXT_MODEL', default='claude-haiku-4-5')
CLAUDE_SEARCH_MODEL = config('CLAUDE_SEARCH_MODEL', default='claude-sonnet-4-6')
DOC_PROCESSOR_TIMEOUT = config('DOC_PROCESSOR_TIMEOUT', default=300, cast=int)

# Database Configuration
# 
# Railway-friendly setup:
# - Local: Uses PostgreSQL/pgvector. DATABASE_URL defaults to the local
#   docker-compose database if it is not provided.
# - Railway: Automatically uses PostgreSQL when DATABASE_URL is provided
# 
# To use PostgreSQL locally:
#   1. Install PostgreSQL locally
#   2. Create a database
#   3. Set DATABASE_URL in .env: postgresql://user:password@localhost:5432/dbname
#
# Railway automatically provides DATABASE_URL when you add a PostgreSQL service.
DATABASE_URL = config(
    'DATABASE_URL',
    default='postgresql://postgres:postgres@localhost:5432/indian_alt',
)

parsed_config = dj_database_url.parse(
    DATABASE_URL,
    conn_max_age=config('DB_CONN_MAX_AGE', default=600, cast=int),
    # Railway Postgres requires SSL, but allow override for local dev.
    ssl_require=config('DB_SSL_REQUIRE', default=False, cast=bool),
)

if parsed_config.get('ENGINE') != 'django.db.backends.postgresql':
    raise RuntimeError('PostgreSQL with pgvector is required. Set DATABASE_URL to a PostgreSQL database.')

if 'OPTIONS' not in parsed_config:
    parsed_config['OPTIONS'] = {}

if parsed_config.get('HOST') and 'railway.app' in str(parsed_config.get('HOST', '')):
    parsed_config['OPTIONS']['sslmode'] = 'require'

DATABASES = {
    'default': parsed_config,
}

# Venture Intelligence API
VENTURE_INTELLIGENCE_API_KEY = config('VENTURE_INTELLIGENCE_API_KEY', default='')
VENTURE_INTELLIGENCE_BASE_URL = config('VENTURE_INTELLIGENCE_BASE_URL', default='https://api-hub.ventureintelligence.com')

# Private resumable extraction checkpoints must never be served through MEDIA_URL.
FINANCIAL_EXTRACTION_ROOT = Path(config('FINANCIAL_EXTRACTION_ROOT', default=str(BASE_DIR / 'private_financial_batches')))
