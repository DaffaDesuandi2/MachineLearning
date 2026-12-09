from typing import Any, Dict, List, Literal, Optional, Set
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .config import DEFAULT_FEATURE_SPECS

_ALLOWED_CATEGORIES: Dict[str, Set[str]] = {
    spec["name"]: set(spec.get("values", []))
    for spec in DEFAULT_FEATURE_SPECS
    if spec.get("type") == "categorical" and spec.get("values")
}


class ScreeningInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    jenjang_dan_rumpun_studi: str = Field(..., min_length=1)
    status_perguruan_tinggi: str = Field(..., min_length=1)
    provinsi_domisili_kampus: str = Field(..., min_length=1)
    semester_studi: int = Field(..., ge=1, le=14)
    golongan_ukt: str = Field(..., min_length=1)
    indeks_prestasi_kumulatif_ipk: float = Field(..., ge=0.0, le=4.0)
    beban_sks_semester_ini: int = Field(..., ge=0, le=26)
    durasi_layar_harian_jam: float = Field(..., ge=0.0, le=24.0)
    durasi_tidur_harian_jam: float = Field(..., ge=0.0, le=24.0)
    kondisi_tempat_tinggal: str = Field(..., min_length=1)
    pengeluaran_bulanan_total_idr: float = Field(..., ge=0.0, le=50000000.0)
    aktivitas_pekerjaan_sampingan: str = Field(..., min_length=1)
    skor_tekanan_finansial: int = Field(..., ge=1, le=5)
    skor_kecemasan_akademik: int = Field(..., ge=1, le=5)
    skor_tekanan_masa_depan_karir: int = Field(..., ge=1, le=5)
    skor_kesepian_dan_isolasi_sosial: int = Field(..., ge=1, le=5)
    frekuensi_keluhan_somatik_mingguan: int = Field(..., ge=0, le=7)

    @model_validator(mode="after")
    def validate_categorical_values(self) -> "ScreeningInput":
        for field_name, allowed in _ALLOWED_CATEGORIES.items():
            val = getattr(self, field_name)
            if val not in allowed:
                raise ValueError(
                    f"Nilai '{val}' tidak valid untuk kolom '{field_name}'."
                )
        return self


class FactorItem(BaseModel):
    feature: str
    label: str
    direction: Literal["meningkatkan", "menurunkan"]
    impact: float = Field(..., ge=0.0)


class HelpCTA(BaseModel):
    show_prominent: bool
    emergency_note: Optional[str] = None


class ScreeningOutput(BaseModel):
    request_id: str
    risk_level: str
    risk_index: int = Field(..., ge=0)
    probabilities: Dict[str, float]
    top_factors: List[FactorItem]
    recommendations: List[str]
    help_cta: HelpCTA
    model_version: str
    disclaimer: str


class FieldErrorDetail(BaseModel):
    field: str
    message: str


class ValidationErrorResponse(BaseModel):
    error: Literal["validation_error"] = "validation_error"
    fields: List[FieldErrorDetail]


class RateLimitErrorResponse(BaseModel):
    error: Literal["rate_limited"] = "rate_limited"
    retry_after: int = 30


class InternalErrorResponse(BaseModel):
    error: Literal["internal_error"] = "internal_error"
    request_id: str


class ModelUnavailableResponse(BaseModel):
    error: Literal["model_unavailable"] = "model_unavailable"


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: Optional[str] = None


class FormSchemaResponse(BaseModel):
    version: str
    features: List[Dict[str, Any]]


class ModelInfoResponse(BaseModel):
    version: str
    labels: List[str]
    metrics_test: Dict[str, Any]
    top10_features: List[Dict[str, Any]]
    limitations: List[str]