FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY frontend/requirements.txt /app/requirements.txt

RUN python -m pip install --upgrade pip \
    && pip install -r /app/requirements.txt

COPY frontend/dashboard.py /app/dashboard.py

EXPOSE 8501

CMD ["streamlit", "run", "/app/dashboard.py", "--server.address=0.0.0.0", "--server.port=8501"]
