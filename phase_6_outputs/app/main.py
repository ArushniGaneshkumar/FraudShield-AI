import os, json, uuid, logging
import time
from pathlib import Path
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import create_engine, text

ROOT = Path(os.environ.get("FRAUDSHIELD_ROOT", "/content/gdrive/MyDrive/FraudShield_AI"))
BUNDLE_PATH = ROOT / "phase_4_outputs/models/fraudshield_adapter_bundle.joblib"
AUDIT_PATH = ROOT / "phase_6_outputs/logs/decision_audit.jsonl"
DATABASE_URL = os.environ.get("DATABASE_URL")
TOP_K = 5
THRESHOLDS = {"ulb": 0.25, "ieee_cis": 0.67, "elliptic": 0.76}

DOMAIN_STATUS = {
    "ulb": "ENABLED",
    "ieee_cis": "DISABLED_ARTIFACT_VALIDATION_FAILED",
    "elliptic": "DISABLED_ARTIFACT_VALIDATION_FAILED",
}
state = {
    "ready": False, "bundle": None, "ulb_model": None, "ulb_columns": [],
    "ulb_explainer": None, "ieee_model": None, "ieee_columns": [],
    "ieee_maps": {}, "ieee_model_type": None,
    "elliptic_model": None, "elliptic_columns": [],
    "elliptic_model_type": None,
    "model_type": None, "model": None, "columns": None,
    "threshold": THRESHOLDS["ulb"], "explainer": None,
    "load_error": None, "db_engine": None, "db_connected": False,
    "db_error": None,
}
logger = logging.getLogger("fraudshield")
logger.setLevel(logging.INFO)


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    domain: str
    features: dict[str, Any] = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def check_domain(self):
        if self.domain not in DOMAIN_STATUS:
            raise ValueError("Unsupported domain.")
        return self


def _resolve_path(value):
    path = Path(str(value))
    return path if path.is_absolute() else ROOT / path


def _load_ieee(bundle):
    """Load IEEE only when its complete frozen inference contract is present."""
    required = ("ieee_model_path", "ieee_columns", "ieee_maps")
    if not all(k in bundle and bundle[k] is not None for k in required):
        raise ValueError("IEEE bundle is missing model path, columns, or category maps.")
    model_path = _resolve_path(bundle["ieee_model_path"])
    if not model_path.exists():
        raise FileNotFoundError(f"IEEE LightGBM model not found: {model_path}")
    columns = list(bundle["ieee_columns"])
    maps = bundle["ieee_maps"]
    if len(columns) != 454 or len(set(columns)) != 454:
        raise ValueError(f"IEEE feature contract invalid: expected 454 unique columns, got {len(columns)}.")
    if not isinstance(maps, dict):
        raise TypeError("IEEE category maps must be a dictionary.")
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise RuntimeError("lightgbm is required to enable IEEE-CIS.") from exc
    model = lgb.Booster(model_file=str(model_path))
    if model.num_feature() != len(columns):
        raise ValueError("IEEE model feature count does not match ieee_columns.")
    return model, columns, maps


def load_artifacts():
    if not BUNDLE_PATH.exists():
        raise FileNotFoundError(f"Adapter bundle not found: {BUNDLE_PATH}")
    bundle = joblib.load(BUNDLE_PATH)

    # Resolve stale absolute paths from older Colab mount locations.
    ieee_model_path = Path(str(bundle.get("ieee_model_path", "")))
    if not ieee_model_path.exists():
        corrected_ieee_path = (
            ROOT / "phase_3_outputs/ieee_cis/models/ieee_lightgbm.txt"
        )
        if corrected_ieee_path.exists():
            bundle["ieee_model_path"] = str(corrected_ieee_path)
            logger.info(
                "Resolved IEEE model path to deployment root: %s",
                corrected_ieee_path
            )

    required = {"ulb_model", "ulb_columns", "thresholds"}
    missing = required - set(bundle)
    if missing:
        raise ValueError(f"Bundle missing required keys: {sorted(missing)}")

    ulb_model = bundle["ulb_model"]
    ulb_columns = list(bundle["ulb_columns"])
    if len(ulb_columns) != 35 or len(set(ulb_columns)) != 35:
        raise ValueError("Invalid ULB feature contract.")
    if getattr(ulb_model, "n_features_in_", None) != 35 or not hasattr(ulb_model, "predict_proba"):
        raise ValueError("ULB model feature contract or predict_proba is invalid.")
    ulb_threshold = float(bundle.get("thresholds", {}).get("ulb", THRESHOLDS["ulb"]))
    if not np.isclose(ulb_threshold, THRESHOLDS["ulb"]):
        raise ValueError("ULB threshold mismatch.")
    ulb_explainer = shap.TreeExplainer(ulb_model)

    state.update({
        "bundle": bundle, "ulb_model": ulb_model, "ulb_columns": ulb_columns, "model": ulb_model, "columns": ulb_columns, "explainer": ulb_explainer,
        "ulb_explainer": ulb_explainer, "model_type": type(ulb_model).__name__,
        "ready": True, "load_error": None,
    })
    # IEEE is independently gated; its failure must never take ULB offline.
    try:
        ieee_model, ieee_columns, ieee_maps = _load_ieee(bundle)
        state.update({"ieee_model": ieee_model, "ieee_columns": ieee_columns,
                      "ieee_maps": ieee_maps, "ieee_model_type": "LightGBM Booster"})
        DOMAIN_STATUS["ieee_cis"] = "ENABLED"
        logger.info("IEEE-CIS adapter loaded and feature contract validated.")
    except Exception as exc:
        state.update({"ieee_model": None, "ieee_columns": [], "ieee_maps": {},
                      "ieee_model_type": None})
        DOMAIN_STATUS["ieee_cis"] = "DISABLED_ARTIFACT_VALIDATION_FAILED"
        logger.warning("IEEE-CIS remains disabled: %s", exc)

    # Elliptic transaction classifier: independent artifact gate.
    try:
        elliptic_model = bundle["elliptic_model"]
        elliptic_columns = list(bundle["elliptic_columns"])

        if len(elliptic_columns) != 180:
            raise ValueError(
                f"Expected 180 Elliptic features, got {len(elliptic_columns)}."
            )

        if len(set(elliptic_columns)) != 180:
            raise ValueError("Elliptic feature columns are not unique.")

        if getattr(elliptic_model, "n_features_in_", None) != 180:
            raise ValueError("Elliptic model feature count mismatch.")

        if not hasattr(elliptic_model, "predict_proba"):
            raise ValueError("Elliptic model lacks predict_proba.")

        if list(elliptic_model.classes_) != [0, 1]:
            raise ValueError("Elliptic model must expose classes [0, 1].")

        state.update({
            "elliptic_model": elliptic_model,
            "elliptic_columns": elliptic_columns,
            "elliptic_model_type": type(elliptic_model).__name__,
        })

        DOMAIN_STATUS["elliptic"] = (
            "ENABLED_ENGINEERED_FEATURE_INFERENCE"
        )

        logger.info(
            "Elliptic XGBoost model loaded; 180-feature contract validated."
        )

    except Exception as exc:
        state.update({
            "elliptic_model": None,
            "elliptic_columns": [],
            "elliptic_model_type": None,
        })
        DOMAIN_STATUS["elliptic"] = (
            "DISABLED_ARTIFACT_VALIDATION_FAILED"
        )
        logger.warning("Elliptic remains disabled: %s", exc)


def _setup_database():
    if not DATABASE_URL:
        logger.warning("DATABASE_URL not configured; PostgreSQL persistence disabled.")
        return
    db_url = DATABASE_URL
    if db_url.startswith("postgresql://"):
        db_url = db_url.replace("postgresql://", "postgresql+psycopg2://", 1)
    engine = create_engine(db_url, pool_pre_ping=True, pool_size=3, max_overflow=2, pool_recycle=1800)
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    state.update({"db_engine": engine, "db_connected": True, "db_error": None})


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        load_artifacts()

        try:
            _setup_database()
        except Exception as exc:
            state["db_connected"] = False
            state["db_error"] = str(exc)
            logger.exception(
                "Neon connection failed; scoring remains available."
            )

    except Exception as exc:
        state.update({"ready": False, "load_error": str(exc)})
        logger.exception("Backend initialization failed")

    # Start Phase 7 only after the database connection is verified.
    if state.get("ready") and state.get("db_connected"):
        try:
            from app.phase7_streaming import start_worker
            await start_worker()
        except Exception:
            logger.exception("Phase 7 worker startup failed")

    try:
        yield
    finally:
        try:
            from app.phase7_streaming import stop_worker
            await stop_worker()
        except Exception:
            logger.exception("Phase 7 worker shutdown failed")

        state["ready"] = False

        if state.get("db_engine") is not None:
            state["db_engine"].dispose()
            state["db_engine"] = None
            state["db_connected"] = False


# PHASE8_SECURITY_HARDENING
HARDENED_MODE = os.environ.get("FRAUDSHIELD_HARDENED_MODE", "false").lower() == "true"
API_KEY = os.environ.get("FRAUDSHIELD_API_KEY")

app = FastAPI(
    title="FraudShield AI API",
    description="Domain-aware fraud scoring API for ULB, IEEE-CIS, and engineered-feature Elliptic transaction classification.",
    version="1.2.0",
    lifespan=lifespan,
)

@app.middleware("http")
async def phase8_security_middleware(request, call_next):
    if HARDENED_MODE and request.url.path.startswith("/v1/"):
        if not API_KEY:
            from fastapi.responses import JSONResponse
            return JSONResponse(
                status_code=503,
                content={"error": "API_AUTHENTICATION_NOT_CONFIGURED"}
            )

        import hmac
        supplied_key = request.headers.get("X-API-Key", "")
        if not hmac.compare_digest(supplied_key, API_KEY):
            from fastapi.responses import JSONResponse
            return JSONResponse(
                status_code=401,
                content={"error": "UNAUTHORIZED"}
            )

    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'"

    return response



@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, exc: Exception):
    logger.exception("Unhandled API error")
    return JSONResponse(status_code=500, content={"error": "INTERNAL_SERVER_ERROR",
                                                   "message": "An unexpected server error occurred."})


@app.get("/")
def root():
    return {"project": "FraudShield AI", "phase": "6.6", "service": "FastAPI Backend", "documentation": "/docs"}


@app.get("/health")
def health():
    return {"status": "healthy", "service": "fraudshield-api",
            "timestamp_utc": datetime.now(timezone.utc).isoformat()}


@app.get("/ready")
def readiness():
    return {"ready": state["ready"], "ulb_model_loaded": state["ulb_model"] is not None,
            "ulb_explainer_loaded": state["ulb_explainer"] is not None, "explainer_loaded": state["ulb_explainer"] is not None,
            "ieee_model_loaded": state["ieee_model"] is not None,
            "database_connected": state["db_connected"], "database_error": state["db_error"],
            "load_error": state["load_error"]}


@app.get("/v1/models")
def model_information():
    return {
        "models": {
            "ulb": {
                "status": DOMAIN_STATUS["ulb"],
                "model": state["model_type"],
                "feature_count": len(state["ulb_columns"]),
                "threshold": THRESHOLDS["ulb"],
                "explainability": "TreeSHAP enabled",
            },
            "ieee_cis": {
                "status": DOMAIN_STATUS["ieee_cis"],
                "model": state["ieee_model_type"] or "LightGBM",
                "feature_count": len(state["ieee_columns"]),
                "threshold": THRESHOLDS["ieee_cis"],
                "explainability": "TreeSHAP enabled",
            },
            "elliptic": {
                "status": DOMAIN_STATUS["elliptic"],
                "model": state["elliptic_model_type"] or "XGBoost",
                "feature_count": len(state["elliptic_columns"]),
                "threshold": THRESHOLDS["elliptic"],
                "input_mode": "Pre-engineered transaction features",
                "graph_inference": "Not implemented",
                "explainability": "TreeSHAP enabled",
            },
        },
        "automatic_blocking": False,
        "probability_calibration": "Not independently validated",
    }


def _reject_unavailable(domain):
    if domain not in ("ulb", "ieee_cis", "elliptic"):
        raise HTTPException(422, detail="Unsupported domain.")

    if not state["ready"]:
        raise HTTPException(503, detail="Model service is not ready.")

    model_keys = {
        "ulb": "ulb_model",
        "ieee_cis": "ieee_model",
        "elliptic": "elliptic_model",
    }

    if state.get(model_keys[domain]) is None:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "DOMAIN_NOT_ENABLED",
                "domain": domain,
                "reason": DOMAIN_STATUS[domain],
            },
        )


def _validate_numeric(value, name):
    if value is None or isinstance(value, bool):
        raise HTTPException(422, detail=f"Invalid value for feature: {name}")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise HTTPException(422, detail=f"Invalid numeric value for feature: {name}")
    if not np.isfinite(number):
        raise HTTPException(422, detail=f"Non-finite value for feature: {name}")
    return number


def build_ulb_frame(features):
    cols = state["ulb_columns"]
    missing, extra = set(cols) - set(features), set(features) - set(cols)
    if missing or extra:
        raise HTTPException(422, detail={"code": "FEATURE_CONTRACT_MISMATCH",
                         "missing_feature_count": len(missing), "unexpected_feature_count": len(extra),
                         "missing_features": sorted(missing)[:20], "unexpected_features": sorted(extra)[:20]})
    return pd.DataFrame([[ _validate_numeric(features[c], c) for c in cols ]], columns=cols)


def _category_values(mapping):
    if isinstance(mapping, dict):
        # Phase 3 maps may be category->integer or integer->category.
        if all(isinstance(v, (int, np.integer)) for v in mapping.values()):
            return {str(k): int(v) for k, v in mapping.items()}
        if all(str(k).lstrip("-").isdigit() for k in mapping.keys()):
            return {str(v): int(k) for k, v in mapping.items()}
    if isinstance(mapping, (list, tuple, np.ndarray, pd.Index)):
        return {str(v): i for i, v in enumerate(mapping)}
    raise ValueError("Unsupported IEEE category-map representation.")


def build_ieee_frame(features):
    cols = state["ieee_columns"]
    missing, extra = set(cols) - set(features), set(features) - set(cols)
    if missing or extra:
        raise HTTPException(422, detail={"code": "FEATURE_CONTRACT_MISMATCH",
                         "missing_feature_count": len(missing), "unexpected_feature_count": len(extra),
                         "missing_features": sorted(missing)[:20], "unexpected_features": sorted(extra)[:20]})
    maps = state["ieee_maps"]
    encoded = {}
    for col in cols:
        value = features[col]
        if col in maps:
            lookup = _category_values(maps[col])
            key = "__MISSING__" if value is None else str(value)
            # Match Phase 3: unknown categories map to -1 (LightGBM missing).
            encoded[col] = lookup.get(key, -1)
        else:
            # IEEE numeric features may legitimately be missing.
            # Preserve missing values as NaN for native LightGBM handling.
            if value is None or pd.isna(value):
                encoded[col] = np.nan
            else:
                encoded[col] = _validate_numeric(value, col)

    frame = pd.DataFrame([[encoded[c] for c in cols]], columns=cols)
    for col in cols:
        if col not in maps:
            frame[col] = pd.to_numeric(frame[col], errors="coerce").astype("float32")
        else:
            frame[col] = pd.to_numeric(frame[col], errors="coerce").fillna(-1).astype("int32")
    return frame


def build_elliptic_frame(features):
    cols = state["elliptic_columns"]

    missing = set(cols) - set(features)
    extra = set(features) - set(cols)

    if missing or extra:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "FEATURE_CONTRACT_MISMATCH",
                "missing_feature_count": len(missing),
                "unexpected_feature_count": len(extra),
                "missing_features": sorted(missing)[:20],
                "unexpected_features": sorted(extra)[:20],
            },
        )

    values = [_validate_numeric(features[c], c) for c in cols]
    return pd.DataFrame([values], columns=cols)


def build_frame(payload):
    _reject_unavailable(payload.domain)

    if payload.domain == "ulb":
        return build_ulb_frame(payload.features)

    if payload.domain == "ieee_cis":
        return build_ieee_frame(payload.features)

    if payload.domain == "elliptic":
        return build_elliptic_frame(payload.features)

    raise HTTPException(status_code=422, detail="Unsupported domain.")


def positive_class_index(model):
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("Fraud class label 1 not found.")
    return classes.index(1)


def calculate_score(domain, frame):
    if domain == "ulb":
        model = state["ulb_model"]
        score = float(
            model.predict_proba(frame)[0, positive_class_index(model)]
        )

    elif domain == "ieee_cis":
        # LightGBM Booster returns positive-class probabilities.
        prediction = np.asarray(state["ieee_model"].predict(frame))
        if prediction.size != 1:
            raise ValueError(
                f"Unexpected IEEE prediction shape: {prediction.shape}"
            )
        score = float(prediction.reshape(-1)[0])

    elif domain == "elliptic":
        model = state["elliptic_model"]
        score = float(
            model.predict_proba(frame)[0, positive_class_index(model)]
        )

    else:
        raise ValueError(f"Unsupported scoring domain: {domain}")

    if not np.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Invalid model score.")

    return score


def get_decision(domain, score):
    threshold = THRESHOLDS[domain]
    if score >= threshold:
        return "HIGH", "REVIEW"
    if score >= threshold * 0.5:
        return "ELEVATED", "APPROVE"
    return "LOW", "APPROVE"


def extract_shap_values(frame):
    model = state["ulb_model"]
    raw = state["ulb_explainer"].shap_values(frame)
    idx = positive_class_index(model)
    if isinstance(raw, list):
        values = np.asarray(raw[idx])[0]
    else:
        raw = np.asarray(raw)
        if raw.ndim == 3:
            values = raw[0, :, idx]
        elif raw.ndim == 2:
            values = raw[0]
        else:
            raise ValueError(f"Unsupported SHAP output shape: {raw.shape}")
    expected = np.asarray(state["ulb_explainer"].expected_value)
    baseline = float(expected) if expected.ndim == 0 else float(expected.reshape(-1)[idx])
    values = np.asarray(values, dtype=float).reshape(-1)
    if len(values) != len(state["ulb_columns"]) or not np.isfinite(values).all() or not np.isfinite(baseline):
        raise ValueError("Invalid SHAP output.")
    return values, baseline


def make_explanation(frame, score):
    values, baseline = extract_shap_values(frame)
    reconstructed = baseline + float(values.sum())
    pairs = [{"feature": c, "shap_value": float(v)} for c, v in zip(state["ulb_columns"], values)]
    positive = sorted((x for x in pairs if x["shap_value"] > 0), key=lambda x: x["shap_value"], reverse=True)[:TOP_K]
    negative = sorted((x for x in pairs if x["shap_value"] < 0), key=lambda x: x["shap_value"])[:TOP_K]
    def describe(items, direction):
        if not items:
            return f"No {direction} SHAP contributors were identified."
        names = ", ".join(x["feature"] for x in items)
        return (f"The strongest features pushing the model score toward fraud were: {names}."
                if direction == "positive" else
                f"The strongest features pushing the model score away from fraud were: {names}.")
    return {"baseline_score": baseline, "shap_sum": float(values.sum()),
            "reconstructed_score": reconstructed, "model_score": score,
            "absolute_difference": float(abs(reconstructed-score)),
            "additivity_check_passed": bool(abs(reconstructed-score) <= 1e-4),
            "top_positive_contributors": positive, "top_negative_contributors": negative,
            "human_readable_summary": describe(positive, "positive") + " " + describe(negative, "negative"),
            "interpretation_note": "SHAP describes model behaviour, not causality. Feature contributions are not proof of fraud."}



def make_tree_explanation(domain, frame, score):
    """Explain one LightGBM or XGBoost prediction using TreeSHAP."""
    if domain == "ieee_cis":
        model = state["ieee_model"]
        columns = state["ieee_columns"]
    elif domain == "elliptic":
        model = state["elliptic_model"]
        columns = state["elliptic_columns"]
    else:
        raise ValueError("Unsupported tree explanation domain.")

    explainer = shap.TreeExplainer(model)
    raw_values = explainer.shap_values(frame)
    raw_base = explainer.expected_value

    # Normalize binary classifier SHAP output to the positive class.
    if isinstance(raw_values, list):
        values = np.asarray(raw_values[-1], dtype=float)
    else:
        values = np.asarray(raw_values, dtype=float)

    if values.ndim == 3:
        values = values[0, :, -1]
    elif values.ndim == 2:
        values = values[0]
    else:
        raise ValueError(f"Unexpected SHAP dimensions: {values.shape}")

    base_array = np.asarray(raw_base, dtype=float).reshape(-1)
    baseline = float(base_array[-1])

    if len(values) != len(columns):
        raise ValueError("SHAP output does not match the model feature contract.")

    # Reject invalid model outputs rather than returning misleading explanations.
    if not np.isfinite(baseline):
        raise ValueError("SHAP baseline contains a non-finite value.")

    if not np.isfinite(values).all():
        raise ValueError("SHAP contributions contain non-finite values.")

    if not np.isfinite(float(score)):
        raise ValueError("Model score contains a non-finite value.")

    # Missing input feature values are represented as JSON null, not NaN.
    pairs = []
    missing_feature_values = 0

    for name, value in zip(columns, values):
        feature_value = frame.iloc[0][name]

        try:
            feature_value = float(feature_value)
            if not np.isfinite(feature_value):
                feature_value = None
                missing_feature_values += 1
        except (TypeError, ValueError):
            feature_value = None
            missing_feature_values += 1

        value = float(value)

        pairs.append({
            "feature": str(name),
            "feature_value": feature_value,
            "shap_value": value,
            "direction": (
                "toward_fraud" if value > 0 else
                "away_from_fraud" if value < 0 else "neutral"
            )
        })

    positive = sorted(
        [x for x in pairs if x["shap_value"] > 0],
        key=lambda x: x["shap_value"], reverse=True
    )[:10]

    negative = sorted(
        [x for x in pairs if x["shap_value"] < 0],
        key=lambda x: x["shap_value"]
    )[:10]

    margin = baseline + float(values.sum())

    return {
        "method": "TreeSHAP",
        "output_space": "raw_model_margin",
        "baseline_raw_output": baseline,
        "shap_sum_raw_output": float(values.sum()),
        "reconstructed_raw_output": float(margin),
        "model_score_probability": float(score),
        "top_positive_contributors": positive,
        "top_negative_contributors": negative,
        "human_readable_summary": (
            "Positive SHAP values push the model output toward the fraud class. "
            "Negative SHAP values push it away from the fraud class. "
            "Values are raw model-output contributions, not probability percentages."
        ),
        "interpretation_note": (
            "SHAP describes how this model's features contributed to its output. "
            "It does not establish causation or prove fraud. "
            "Elliptic explanations apply to the supplied engineered features, "
            "not to a complete graph-neighbourhood explanation."
        )
    }

def append_audit(record):
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with AUDIT_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, separators=(",", ":"), default=str) + "\n")


def persist_audit_to_postgres(record):
    engine = state.get("db_engine")
    if engine is None:
        return False
    statement = text("""INSERT INTO public.fraud_decision_audit
      (request_id, domain, model_name, model_version, model_score, decision_threshold,
       risk_band, recommended_action, explanation_available, explanation_metadata,
       processing_time_ms, created_at)
      VALUES (:request_id, :domain, :model_name, :model_version, :model_score, :decision_threshold,
       :risk_band, :recommended_action, :explanation_available,
       CAST(:explanation_metadata AS jsonb), :processing_time_ms, :created_at)
      ON CONFLICT (request_id) DO NOTHING""")
    params = {"request_id": record["request_id"], "domain": record["domain"],
              "model_name": record["model"], "model_version": record["model_version"],
              "model_score": record["model_score"], "decision_threshold": record["threshold"],
              "risk_band": record["risk_level"], "recommended_action": record["recommended_action"],
              "explanation_available": record["explanation_generated"],
              "explanation_metadata": json.dumps({"source": "fraudshield_fastapi",
                                                   "explanation_generated": record["explanation_generated"]}),
              "processing_time_ms": record.get("processing_time_ms"), "created_at": record["timestamp_utc"]}
    with engine.begin() as conn:
        conn.execute(statement, params)
    return True


def write_audit(record):
    """
    Persist every decision to PostgreSQL when available.
    Fall back to the local JSONL audit file when PostgreSQL
    is unavailable. Never silently discard an audit record.
    """
    postgres_error = None

    try:
        if persist_audit_to_postgres(record):
            try:
                append_audit(record)
            except Exception:
                logger.exception(
                    "PostgreSQL audit succeeded, but local JSONL "
                    "secondary copy failed."
                )
            return True
    except Exception as exc:
        postgres_error = exc
        logger.warning(
            "PostgreSQL audit unavailable; attempting local fallback: %s",
            type(exc).__name__
        )

    try:
        append_audit(record)
        logger.warning(
            "Audit record persisted using local JSONL fallback. "
            "PostgreSQL is not currently available."
        )
        return True
    except Exception:
        logger.exception("Both audit persistence methods failed.")
        if postgres_error is not None:
            raise RuntimeError(
                "PostgreSQL and local JSONL audit persistence failed."
            ) from postgres_error
        raise


def model_identity(domain):
    if domain == "ulb":
        return state["model_type"], "phase_3_ulb_randomforest"

    if domain == "ieee_cis":
        return state["ieee_model_type"], "phase_3_ieee_cis_lightgbm"

    if domain == "elliptic":
        return state["elliptic_model_type"], "phase_3_elliptic_xgboost_180f"

    raise ValueError(f"Unsupported model domain: {domain}")


def build_audit(domain, request_id, score, risk, action, explanation=False):
    model_name, version = model_identity(domain)
    return {"request_id": request_id, "domain": domain, "model": model_name,
            "model_version": version, "model_score": score, "threshold": THRESHOLDS[domain],
            "risk_level": risk, "recommended_action": action, "explanation_generated": explanation,
            "timestamp_utc": datetime.now(timezone.utc).isoformat()}


@app.post("/v1/score")

def score_transaction(payload: ScoreRequest):
    start_time = time.perf_counter()

    frame = build_frame(payload)

    try:
        score = calculate_score(payload.domain, frame)
    except Exception:
        logger.exception("%s scoring failed", payload.domain)
        raise HTTPException(
            500,
            detail="Transaction inference failed."
        )

    risk, action = get_decision(payload.domain, score)
    request_id = str(uuid.uuid4())

    processing_time_ms = (
        time.perf_counter() - start_time
    ) * 1000

    explanation_available = payload.domain == "ulb"

    record = build_audit(
        payload.domain,
        request_id,
        score,
        risk,
        action,
        explanation_available
    )

    record["processing_time_ms"] = processing_time_ms

    write_audit(record)

    model_name, _ = model_identity(payload.domain)

    return {
        "request_id": request_id,
        "domain": payload.domain,
        "model": model_name,
        "model_score": score,
        "threshold": THRESHOLDS[payload.domain],
        "risk_level": risk,
        "recommended_action": action,
        "score_interpretation": (
            "Model score, not an independently calibrated "
            "real-world fraud probability."
        ),
        "explanation_available": explanation_available,
        "timestamp_utc": record["timestamp_utc"]
    }


@app.post("/v1/explain")
def explain_transaction(payload: ScoreRequest):
    domain = payload.domain
    model_keys = {
        "ulb": "ulb_model",
        "ieee_cis": "ieee_model",
        "elliptic": "elliptic_model",
    }

    if domain not in model_keys:
        raise HTTPException(status_code=422, detail="Unsupported domain.")

    if state.get(model_keys[domain]) is None:
        _reject_unavailable(domain)

    frame = build_frame(payload)

    try:
        score = calculate_score(domain, frame)

        if domain == "ulb":
            explanation = make_explanation(frame, score)
            explanation["method"] = "TreeSHAP"
            explanation["output_space"] = "probability"
            explanation["theoretical_interpretation"] = (
                "The baseline score represents the model's expected output "
                "before considering this transaction's feature contributions. "
                "Positive SHAP contributions increase the predicted fraud score; "
                "negative contributions decrease it. The final score is compared "
                "with the configured ULB decision threshold. A score at or above "
                "the threshold receives the backend's higher-risk decision. "
                "This is a model assessment, not proof of fraudulent activity."
            )
        else:
            explanation = make_tree_explanation(domain, frame, score)

    except HTTPException:
        raise
    except Exception:
        logger.exception("%s SHAP explanation failed", domain)
        raise HTTPException(
            status_code=500,
            detail=f"Could not generate {domain} explanation."
        )

    risk, action = get_decision(domain, score)
    request_id = str(uuid.uuid4())
    record = build_audit(domain, request_id, score, risk, action, True)
    write_audit(record)

    return {
        "request_id": request_id,
        "domain": domain,
        "model": model_identity(domain)[0],
        "model_score": score,
        "threshold": THRESHOLDS[domain],
        "risk_level": risk,
        "recommended_action": action,
        "explanation": explanation,
        "timestamp_utc": record["timestamp_utc"]
    }

# Phase 7: asynchronous transaction event processing
from app.phase7_streaming import router as phase7_router
app.include_router(phase7_router)

from app.phase7_metrics import router as phase7_metrics_router
app.include_router(phase7_metrics_router)
