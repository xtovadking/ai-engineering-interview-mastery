FROM python:3.12.16-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY environment ./environment
RUN python -m pip install --no-cache-dir -r environment/requirements-core.txt -r environment/requirements-distributed.txt
COPY --chown=10001:10001 eaep ./eaep
COPY --chown=10001:10001 migrations ./migrations
COPY --chown=10001:10001 artifacts/ml ./artifacts/ml
COPY --chown=10001:10001 reports/ml_baseline.json ./reports/ml_baseline.json
COPY --chown=10001:10001 datasets/tickets.jsonl ./datasets/tickets.jsonl
USER 10001:10001
CMD ["python","-m","uvicorn","eaep.distributed.service_entry:app_factory","--factory","--host","0.0.0.0","--port","8000"]
