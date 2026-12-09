import logging
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import ALLOWED_ORIGINS, RATE_LIMIT_PER_MINUTE
from .content import DISCLAIMER, build_help_cta, get_recommendations
from .model_service import ModelService
from .schemas import (
    FormSchemaResponse,
    HealthResponse,
    ModelInfoResponse,
    ScreeningInput,
    ScreeningOutput,
)

logger = logging.getLogger("mindcare.api")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

try:
    from slowapi import Limiter, _rate_limit_exceeded_handler
    from slowapi.errors import RateLimitExceeded
    from slowapi.middleware import SlowAPIMiddleware
    from slowapi.util import get_remote_address

    limiter = Limiter(key_func=get_remote_address)
    HAS_SLOWAPI = True
except ImportError:
    limiter = None
    HAS_SLOWAPI = False


def _get_service(request: Request) -> ModelService:
    svc: Any = getattr(request.app.state, "model_service", None)
    if svc is None or not getattr(svc, "model_loaded", False):
        raise HTTPException(status_code=503, detail="model_unavailable")
    return svc


def _format_validation_fields(errors: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    formatted: List[Dict[str, str]] = []
    for err in errors:
        loc = [str(part) for part in err.get("loc", []) if part != "body"]
        field_name = ".".join(loc) if loc else "payload"
        formatted.append(
            {
                "field": field_name,
                "message": str(err.get("msg", "Nilai input tidak valid.")),
            }
        )
    return formatted


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model_service = None
    try:
        app.state.model_service = ModelService()
    except Exception as exc:
        logger.warning("ModelService gagal dimuat saat startup: %s", exc.__class__.__name__)
        app.state.model_service = None

    yield

    if hasattr(app.state, "model_service"):
        app.state.model_service = None


app = FastAPI(
    title="MindCare Backend API",
    version="1.0.0",
    description="API skrining awal tingkat keparahan depresi dan kecemasan akademik mahasiswa (stateless).",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

if HAS_SLOWAPI and limiter is not None:
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    app.add_middleware(SlowAPIMiddleware)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    request_id = str(uuid.uuid4())
    logger.info("request_id=%s path=%s status=422", request_id, request.url.path)
    return JSONResponse(
        status_code=422,
        content={
            "error": "validation_error",
            "fields": _format_validation_fields(exc.errors()),
        },
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    request_id = str(uuid.uuid4())
    logger.info(
        "request_id=%s path=%s status=%s",
        request_id,
        request.url.path,
        exc.status_code,
    )
    if exc.status_code == 503:
        return JSONResponse(
            status_code=503,
            content={"error": "model_unavailable"},
        )
    if exc.status_code == 429:
        return JSONResponse(
            status_code=429,
            content={"error": "rate_limited", "retry_after": 30},
        )
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": "http_error",
            "detail": exc.detail,
            "request_id": request_id,
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    request_id = str(uuid.uuid4())
    logger.error(
        "request_id=%s path=%s status=500 err=%s",
        request_id,
        request.url.path,
        exc.__class__.__name__,
    )
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_error",
            "request_id": request_id,
        },
    )


def _rate_limit_rule():
    if HAS_SLOWAPI and limiter is not None:
        return limiter.limit(f"{RATE_LIMIT_PER_MINUTE}/minute")

    def decorator(func):
        return func

    return decorator


@app.get("/api/v1/health", response_model=HealthResponse)
def health(request: Request):
    svc: Any = getattr(request.app.state, "model_service", None)
    loaded = bool(svc is not None and getattr(svc, "model_loaded", False))
    version = getattr(svc, "version", None) if svc is not None else None
    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
        model_version=version,
    )


@app.get("/api/v1/form-schema", response_model=FormSchemaResponse)
def form_schema(request: Request):
    svc = _get_service(request)
    return FormSchemaResponse(
        version=svc.version,
        features=svc.feature_specs,
    )


@app.get("/api/v1/model-info", response_model=ModelInfoResponse)
def model_info(request: Request):
    svc = _get_service(request)
    return ModelInfoResponse(
        version=svc.version,
        labels=svc.labels,
        metrics_test=svc.metrics_test,
        top10_features=svc.top10_features,
        limitations=svc.limitations,
    )


@app.post("/api/v1/screening", response_model=ScreeningOutput)
@_rate_limit_rule()
def screening(payload: ScreeningInput, request: Request):
    svc = _get_service(request)
    request_id = str(uuid.uuid4())

    # Payload tidak ditulis ke log/database (zero data retention / stateless)
    _, probabilities, risk_level, risk_index, factors = svc.predict_screening(
        payload.model_dump()
    )
    recommendations = get_recommendations(risk_level)
    help_cta = build_help_cta(risk_level)

    logger.info(
        "request_id=%s endpoint=/api/v1/screening status=200 risk_index=%s",
        request_id,
        risk_index,
    )

    return ScreeningOutput(
        request_id=request_id,
        risk_level=risk_level,
        risk_index=risk_index,
        probabilities=probabilities,
        top_factors=factors,
        recommendations=recommendations,
        help_cta=help_cta,
        model_version=svc.version,
        disclaimer=DISCLAIMER,
    )