# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src \
    EHCR_STATE_DIR=/tmp/ehcr-state EHCR_REPORTS_DIR=/tmp/ehcr-reports
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY data ./data
RUN useradd -m app && mkdir -p /tmp/ehcr-state /tmp/ehcr-reports && chown -R app /tmp/ehcr-state /tmp/ehcr-reports
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"
# Workers = vCPU count of the Container Apps replica; autoscaling adds replicas (shared cache => Redis)
CMD ["sh", "-c", "uvicorn ehcr.api:app --host 0.0.0.0 --port 8000 --workers ${WEB_CONCURRENCY:-2} --no-access-log"]
