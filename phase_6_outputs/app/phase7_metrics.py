import asyncio
import logging

from fastapi import APIRouter, HTTPException
from sqlalchemy import text

from app.main import state

logger = logging.getLogger("fraudshield.phase7.metrics")
router = APIRouter(tags=["stream-monitoring"])


def _read_metrics():
    engine = state.get("db_engine")
    if engine is None or not state.get("db_connected"):
        raise RuntimeError("PostgreSQL is not connected.")

    with engine.connect() as conn:
        rows = conn.execute(
            text("""
                SELECT status, COUNT(*) AS event_count
                FROM public.fraud_event_queue
                GROUP BY status
            """)
        ).mappings().all()

        total = conn.execute(
            text("""
                SELECT COUNT(*) FROM public.fraud_event_queue
            """)
        ).scalar_one()

    counts = {
        "queued": 0,
        "processing": 0,
        "completed": 0,
        "failed": 0,
    }

    for row in rows:
        if row["status"] in counts:
            counts[row["status"]] = int(row["event_count"])

    return {
        "total_events": int(total),
        "queued_events": counts["queued"],
        "processing_events": counts["processing"],
        "completed_events": counts["completed"],
        "failed_events": counts["failed"],
    }


@router.get("/v1/stream/metrics")
async def stream_metrics_endpoint():
    from app import phase7_streaming as streaming

    worker = streaming.event_worker_task
    worker_running = (
        worker is not None
        and not worker.done()
        and state.get('db_engine') is not None
        and state.get('db_connected')
    )

    try:
        database_metrics = await asyncio.to_thread(_read_metrics)
    except Exception:
        logger.exception("Could not read durable stream metrics.")
        raise HTTPException(
            status_code=503,
            detail="PostgreSQL metrics are unavailable.",
        )

    return {
        "worker_running": worker_running,
        "worker_id": streaming.WORKER_ID,
        **database_metrics,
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
        "metrics_scope": "Durable PostgreSQL event queue totals.",
    }
