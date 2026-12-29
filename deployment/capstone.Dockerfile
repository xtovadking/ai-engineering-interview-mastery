FROM python:3.12.16-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
COPY environment/requirements-core.txt environment/requirements-capstone.txt ./environment/
RUN pip install --no-cache-dir -r environment/requirements-capstone.txt
COPY eaep ./eaep
COPY datasets/knowledge.jsonl datasets/knowledge.manifest.json datasets/knowledge_release.json ./datasets/
COPY prompts ./prompts
COPY reports/ml_baseline.json ./reports/
COPY artifacts/ml/ticket-urgency-v1.candidate.joblib ./artifacts/ml/
USER 10001:10001
EXPOSE 8000
CMD ["uvicorn", "eaep.capstone:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
