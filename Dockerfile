FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FRAUDSHIELD_ROOT=/app \
    PORT=8000

WORKDIR /app

# Native runtime dependency used by LightGBM.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY phase_6_outputs/app/requirements.txt /app/requirements.txt

RUN python -m pip install --upgrade pip \
    && pip install -r /app/requirements.txt

# Backend application
COPY phase_6_outputs/app /app/phase_6_outputs/app

# Model artifacts required by the backend
COPY phase_3_outputs/ieee_cis/models/ieee_lightgbm.txt \
     /app/phase_3_outputs/ieee_cis/models/ieee_lightgbm.txt

COPY phase_4_outputs/models/fraudshield_adapter_bundle.joblib \
     /app/phase_4_outputs/models/fraudshield_adapter_bundle.joblib

RUN mkdir -p /app/phase_6_outputs/logs

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--app-dir", "/app/phase_6_outputs", "--host", "0.0.0.0", "--port", "8000"]
