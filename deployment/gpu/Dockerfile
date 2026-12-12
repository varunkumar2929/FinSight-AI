FROM finsight_ai-api:gpu-fixed
USER root
COPY --chown=finsight:finsight app /app/app
COPY --chown=finsight:finsight tests /app/tests
COPY --chown=finsight:finsight notebooks/FinSight_Finish.py /app/notebooks/FinSight_Finish.py
COPY --chown=finsight:finsight deployment/gpu/generation.py /app/app/generation.py
COPY deployment/gpu/cuda_boot.py /app/cuda_boot.py
ENTRYPOINT ["python","/app/cuda_boot.py"]
CMD ["uvicorn","app.main:app","--host","0.0.0.0","--port","8000","--workers","1","--no-access-log"]
