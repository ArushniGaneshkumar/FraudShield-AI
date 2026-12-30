import asyncio
import json
import logging
import os
import socket
import time
import uuid
from datetime import datetime, timezone, timedelta
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import text

from app.main import (
    ScoreRequest, build_frame, calculate_score, get_decision,
    build_audit, write_audit, model_identity, THRESHOLDS, state,
)

logger = logging.getLogger("fraudshield.phase7")
router = APIRouter(tags=["real-time-processing"])

POLL_INTERVAL_SECONDS = 0.5
STALE_LOCK_SECONDS = 120
MAX_RETRY_DELAY_SECONDS = 60
WORKER_ID = f"{socket.gethostname()}-{uuid.uuid4().hex[:10]}"

event_worker_task = None
event_queue = None
event_status = {}
status_lock = None


class TransactionEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    domain: str
    features: dict[str, Any] = Field(min_length=1, max_length=500)

    @field_validator("event_id")
    @classmethod
    def validate_event_id(cls, value):
        try:
            return str(uuid.UUID(value))
        except (ValueError, TypeError, AttributeError):
            raise ValueError("event_id must be a valid UUID.")


def _now():
    return datetime.now(timezone.utc).isoformat()


def _engine():
    engine = state.get("db_engine")
    if engine is None or not state.get("db_connected"):
        raise RuntimeError("PostgreSQL is not connected.")
    return engine


def _submit_to_database(event):
    """
    Check duplicate identity, validate new events outside database
    transactions, and persist with conflict-safe insertion.
    """
    expected_payload = {"features": event.features}
    payload = json.dumps(expected_payload, default=str)

    # Short read transaction: check whether this event already exists.
    with _engine().connect() as conn:
        row = conn.execute(
            text("""
                SELECT event_id, domain, payload, status, result
                FROM public.fraud_event_queue
                WHERE event_id = :event_id
            """),
            {"event_id": event.event_id},
        ).mappings().first()

    if row is not None:
        stored_payload = row["payload"]
        if isinstance(stored_payload, str):
            stored_payload = json.loads(stored_payload)

        if row["domain"] != event.domain or stored_payload != expected_payload:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "EVENT_ID_CONFLICT",
                    "message": (
                        "This event_id already exists with a different payload."
                    ),
                },
            )

        return {
            "event_id": event.event_id,
            "domain": row["domain"],
            "status": row["status"],
            "duplicate": True,
            "result": row["result"],
            "status_url": f"/v1/events/{event.event_id}",
        }

    # CPU/model-contract validation happens with no open DB transaction.
    build_frame(
        ScoreRequest(
            domain=event.domain,
            features=event.features,
        )
    )

    # Conflict-safe insert and read are kept in one short transaction.
    with _engine().begin() as conn:
        inserted = conn.execute(
            text("""
                INSERT INTO public.fraud_event_queue
                    (event_id, domain, payload, status)
                VALUES
                    (:event_id, :domain, CAST(:payload AS jsonb), 'queued')
                ON CONFLICT (event_id) DO NOTHING
                RETURNING event_id
            """),
            {
                "event_id": event.event_id,
                "domain": event.domain,
                "payload": payload,
            },
        ).scalar_one_or_none()

        row = conn.execute(
            text("""
                SELECT event_id, domain, payload, status, result
                FROM public.fraud_event_queue
                WHERE event_id = :event_id
            """),
            {"event_id": event.event_id},
        ).mappings().first()

        if row is None:
            raise RuntimeError("Event insert/read failed.")

        stored_payload = row["payload"]
        if isinstance(stored_payload, str):
            stored_payload = json.loads(stored_payload)

        if row["domain"] != event.domain or stored_payload != expected_payload:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "EVENT_ID_CONFLICT",
                    "message": (
                        "This event_id already exists with a different payload."
                    ),
                },
            )

        return {
            "event_id": event.event_id,
            "domain": row["domain"],
            "status": row["status"],
            "duplicate": inserted is None,
            "result": row["result"],
            "status_url": f"/v1/events/{event.event_id}",
        }



def _recover_stale_events():
    with _engine().begin() as conn:
        result = conn.execute(
            text("""
                UPDATE public.fraud_event_queue
                SET
                    status = CASE
                        WHEN attempt_count >= max_attempts THEN 'failed'
                        ELSE 'queued'
                    END,
                    available_at = now(),
                    locked_at = NULL,
                    locked_by = NULL,
                    last_error = COALESCE(
                        last_error,
                        'Worker lock expired; event recovered.'
                    ),
                    completed_at = CASE
                        WHEN attempt_count >= max_attempts THEN now()
                        ELSE NULL
                    END,
                    updated_at = now()
                WHERE status = 'processing'
                  AND locked_at < now() - (:stale_seconds * interval '1 second')
            """),
            {"stale_seconds": STALE_LOCK_SECONDS},
        )
        return result.rowcount


def _claim_one_event():
    with _engine().begin() as conn:
        row = conn.execute(
            text("""
                WITH candidate AS (
                    SELECT event_id
                    FROM public.fraud_event_queue
                    WHERE status = 'queued'
                      AND available_at <= now()
                      AND attempt_count < max_attempts
                    ORDER BY available_at, created_at
                    FOR UPDATE SKIP LOCKED
                    LIMIT 1
                )
                UPDATE public.fraud_event_queue AS q
                SET
                    status = 'processing',
                    attempt_count = q.attempt_count + 1,
                    locked_at = now(),
                    locked_by = :worker_id,
                    updated_at = now()
                FROM candidate
                WHERE q.event_id = candidate.event_id
                RETURNING q.event_id, q.domain, q.payload,
                          q.attempt_count, q.max_attempts
            """),
            {"worker_id": WORKER_ID},
        ).mappings().first()

    if row is None:
        return None

    payload = row["payload"]
    if isinstance(payload, str):
        payload = json.loads(payload)

    return {
        "event_id": str(row["event_id"]),
        "domain": row["domain"],
        "features": payload["features"],
        "attempt_count": row["attempt_count"],
        "max_attempts": row["max_attempts"],
    }


def _process_one(event):
    started = time.perf_counter()

    payload = ScoreRequest(
        domain=event["domain"],
        features=event["features"],
    )

    frame = build_frame(payload)
    score = calculate_score(event["domain"], frame)
    risk, action = get_decision(event["domain"], score)

    model_name, model_version = model_identity(event["domain"])

    processing_time_ms = (
        time.perf_counter() - started
    ) * 1000

    explanation_available = event["domain"] == "ulb"

    audit = build_audit(
        event["domain"],
        event["event_id"],
        score,
        risk,
        action,
        explanation_available,
    )

    audit["event_id"] = event["event_id"]
    audit["processing_time_ms"] = processing_time_ms

    write_audit(audit)

    return {
        "event_id": event["event_id"],
        "request_id": event["event_id"],
        "domain": event["domain"],
        "model": model_name,
        "model_version": model_version,
        "model_score": float(score),
        "threshold": float(THRESHOLDS[event["domain"]]),
        "risk_level": risk,
        "recommended_action": action,
        "explanation_available": explanation_available,
        "status": "completed",
        "processing_time_ms": processing_time_ms,
        "processed_at_utc": _now(),
        "score_interpretation": (
            "Model score, not an independently calibrated "
            "real-world fraud probability."
        ),
    }


def _complete_event(event_id, result):
    with _engine().begin() as conn:
        updated = conn.execute(
            text("""
                UPDATE public.fraud_event_queue
                SET status = 'completed',
                    result = CAST(:result AS jsonb),
                    locked_at = NULL,
                    locked_by = NULL,
                    last_error = NULL,
                    completed_at = now(),
                    updated_at = now()
                WHERE event_id = :event_id
                  AND status = 'processing'
                  AND locked_by = :worker_id
            """),
            {
                "event_id": event_id,
                "worker_id": WORKER_ID,
                "result": json.dumps(result, default=str),
            },
        )
        return updated.rowcount == 1


def _fail_or_retry(event, error):
    attempt = int(event["attempt_count"])
    max_attempts = int(event["max_attempts"])
    terminal = attempt >= max_attempts
    delay = min(2 ** max(0, attempt - 1), MAX_RETRY_DELAY_SECONDS)

    with _engine().begin() as conn:
        conn.execute(
            text("""
                UPDATE public.fraud_event_queue
                SET status = :new_status,
                    available_at = now() + (:delay * interval '1 second'),
                    locked_at = NULL,
                    locked_by = NULL,
                    last_error = :last_error,
                    completed_at = CASE
                        WHEN :terminal THEN now()
                        ELSE NULL
                    END,
                    updated_at = now()
                WHERE event_id = :event_id
                  AND status = 'processing'
                  AND locked_by = :worker_id
            """),
            {
                "event_id": event["event_id"],
                "worker_id": WORKER_ID,
                "new_status": "failed" if terminal else "queued",
                "delay": delay,
                "last_error": str(error)[:2000],
                "terminal": terminal,
            },
        )


def _get_event_from_database(event_id):
    with _engine().connect() as conn:
        row = conn.execute(
            text("""
                SELECT event_id, domain, status, result,
                       attempt_count, max_attempts, last_error,
                       created_at, updated_at, completed_at
                FROM public.fraud_event_queue
                WHERE event_id = :event_id
            """),
            {"event_id": event_id},
        ).mappings().first()

    if row is None:
        return None

    result = row["result"]
    if isinstance(result, str):
        result = json.loads(result)

    def iso(value):
        return value.isoformat() if value else None

    response = {
        "event_id": str(row["event_id"]),
        "domain": row["domain"],
        "status": row["status"],
        "attempt_count": row["attempt_count"],
        "max_attempts": row["max_attempts"],
        "last_error": row["last_error"],
        "created_at_utc": iso(row["created_at"]),
        "updated_at_utc": iso(row["updated_at"]),
        "completed_at_utc": iso(row["completed_at"]),
    }

    if result is not None:
        response["result"] = result

    return response


async def _worker():
    logger.info("Durable Phase 7 worker started: %s", WORKER_ID)

    # Recover stale processing records immediately at startup.
    last_recovery = 0.0
    recovery_interval = max(float(STALE_LOCK_SECONDS) / 2, 30.0)

    while True:
        try:
            now = asyncio.get_running_loop().time()

            if last_recovery == 0.0 or now - last_recovery >= recovery_interval:
                await asyncio.to_thread(_recover_stale_events)
                last_recovery = now

            event = await asyncio.to_thread(_claim_one_event)

            if event is None:
                await asyncio.sleep(POLL_INTERVAL_SECONDS)
                continue

            try:
                result = await asyncio.to_thread(_process_one, event)
                saved = await asyncio.to_thread(
                    _complete_event, event["event_id"], result
                )

                if not saved:
                    logger.warning(
                        "Completion update did not match worker lock: %s",
                        event["event_id"],
                    )

            except Exception as exc:
                logger.exception(
                    "Event processing failed: %s", event["event_id"]
                )
                await asyncio.to_thread(_fail_or_retry, event, exc)

        except asyncio.CancelledError:
            logger.info("Durable Phase 7 worker stopping.")
            raise

        except Exception:
            logger.exception("Durable worker loop error.")
            await asyncio.sleep(2)



async def start_worker():
    global event_worker_task, event_queue, event_status, status_lock

    if state.get("db_engine") is None or not state.get("db_connected"):
        logger.warning(
            "Phase 7 worker NOT started: PostgreSQL unavailable."
        )
        event_worker_task = None
        return False

    if event_worker_task is not None and not event_worker_task.done():
        return True

    event_queue = asyncio.Queue()
    event_status = {}
    status_lock = asyncio.Lock()

    event_worker_task = asyncio.create_task(_worker())

    logger.info(
        "Durable Phase 7 worker scheduled: %s",
        WORKER_ID
    )
    return True


async def stop_worker():
    global event_worker_task

    task = event_worker_task
    if task is not None:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        finally:
            event_worker_task = None


@router.on_event("startup")
async def _startup_event_worker():
    await start_worker()


@router.on_event("shutdown")
async def _shutdown_event_worker():
    await stop_worker()


@router.post("/v1/events", status_code=202)
async def submit_transaction_event(event: TransactionEvent):
    if event.domain not in ("ulb", "ieee_cis", "elliptic"):
        raise HTTPException(status_code=422, detail="Unsupported domain.")

    if not state.get("ready"):
        raise HTTPException(status_code=503, detail="Model service is not ready.")

    model_keys = {
        "ulb": "ulb_model",
        "ieee_cis": "ieee_model",
        "elliptic": "elliptic_model",
    }

    if state.get(model_keys[event.domain]) is None:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "DOMAIN_NOT_ENABLED",
                "domain": event.domain,
                "message": "Requested model is not loaded.",
            },
        )

    if state.get("db_engine") is None or not state.get("db_connected"):
        raise HTTPException(
            status_code=503,
            detail={
                "code": "EVENT_DATABASE_UNAVAILABLE",
                "message": "Durable event submission requires PostgreSQL.",
            },
        )

    try:
        return await asyncio.to_thread(_submit_to_database, event)

    except HTTPException:
        raise

    except Exception:
        logger.exception("Durable event submission failed.")
        raise HTTPException(
            status_code=503,
            detail="Could not persist event to PostgreSQL.",
        )


@router.get("/v1/events/{event_id}")
async def get_transaction_event_status(event_id: str):
    try:
        event_id = str(uuid.UUID(event_id))
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(
            status_code=422,
            detail="event_id must be a valid UUID.",
        )

    if state.get("db_engine") is None or not state.get("db_connected"):
        raise HTTPException(
            status_code=503,
            detail="PostgreSQL status lookup is unavailable.",
        )

    try:
        record = await asyncio.to_thread(
            _get_event_from_database, event_id
        )
    except Exception:
        logger.exception("Event status lookup failed.")
        raise HTTPException(
            status_code=503,
            detail="Could not read event status from PostgreSQL.",
        )

    if record is None:
        raise HTTPException(status_code=404, detail="Event not found.")

    return record


@router.get("/v1/stream/status")
def _queue_snapshot():
    with _engine().connect() as conn:
        rows = conn.execute(
            text("""
                SELECT status, COUNT(*) AS event_count
                FROM public.fraud_event_queue
                GROUP BY status
            """)
        ).mappings().all()

    counts = {
        "queued": 0,
        "processing": 0,
        "completed": 0,
        "failed": 0,
    }

    for row in rows:
        if row["status"] in counts:
            counts[row["status"]] = int(row["event_count"])

    return counts


async def stream_status():
    database_connected = bool(
        state.get("db_engine") is not None
        and state.get("db_connected")
    )

    task_alive = (
        event_worker_task is not None
        and not event_worker_task.done()
    )

    snapshot = None

    if database_connected:
        try:
            snapshot = await asyncio.to_thread(_queue_snapshot)
        except Exception:
            logger.exception("Could not read Phase 7 queue status.")

    return {
        "worker_running": task_alive and database_connected,
        "worker_task_alive": task_alive,
        "worker_id": WORKER_ID,
        "database_connected": database_connected,
        "queue_durability": "postgresql",
        "queue_depth": (
            snapshot["queued"] if snapshot is not None else None
        ),
        "queued_events": (
            snapshot["queued"] if snapshot is not None else None
        ),
        "processing_events": (
            snapshot["processing"] if snapshot is not None else None
        ),
        "completed_events": (
            snapshot["completed"] if snapshot is not None else None
        ),
        "failed_events": (
            snapshot["failed"] if snapshot is not None else None
        ),
        "queue_capacity": "unbounded_database_backed",
        "supported_domains": [
            domain
            for domain, key in (
                ("ulb", "ulb_model"),
                ("ieee_cis", "ieee_model"),
                ("elliptic", "elliptic_model"),
            )
            if state.get(key) is not None
        ],
        "elliptic_status": (
            "ENABLED_ENGINEERED_FEATURE_INFERENCE"
            if state.get("elliptic_model") is not None
            else "DISABLED_ARTIFACT_VALIDATION_FAILED"
        ),
        "timestamp_utc": _now(),
    }
