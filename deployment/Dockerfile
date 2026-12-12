FROM python:3.11-slim
WORKDIR /app
ARG INSTALL_ML=0
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/cache/huggingface
COPY deployment/requirements.txt deployment/requirements-ml.txt ./
RUN if [ "$INSTALL_ML" = "1" ]; then pip install --no-cache-dir -r requirements-ml.txt; else pip install --no-cache-dir -r requirements.txt; fi
RUN useradd --create-home --uid 10001 finsight && mkdir -p /cache/huggingface && chown -R finsight:finsight /cache
COPY --chown=finsight:finsight app ./app
COPY --chown=finsight:finsight tests ./tests
COPY --chown=finsight:finsight notebooks/FinSight_Finish.py ./notebooks/FinSight_Finish.py
USER finsight
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
