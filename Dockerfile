# Ihuza_ai container: dashboard (default) or API only.
#   docker build -t ihuza-ai:1.0 .
#   docker run --rm -p 7860:7860 ihuza-ai:1.0                        -> dashboard
#   docker run --rm -p 7860:7860 -e SERVICE=api ihuza-ai:1.0         -> FastAPI (/docs)
# Needs artifacts/ihuza_model.joblib, artifacts/metadata.json, artifacts/ihuza.db
# (scripts/train_model.py and scripts/build_db.py). No raw data goes into the image.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PYTHONPATH=/home/user/app:/home/user/app/src \
    PORT=7860 SERVICE=dashboard

# non-root user (uid 1000, as Hugging Face Spaces expects)
RUN useradd --create-home --uid 1000 user
WORKDIR /home/user/app

COPY --chown=user requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

COPY --chown=user src/ihuza/ src/ihuza/
COPY --chown=user api/ api/
COPY --chown=user app/ app/
COPY --chown=user .streamlit/config.toml .streamlit/
COPY --chown=user artifacts/ihuza_model.joblib artifacts/metadata.json artifacts/ihuza.db artifacts/
COPY --chown=user reports/fig_hit_at_5.png reports/

USER user
EXPOSE 7860

HEALTHCHECK --interval=60s --timeout=10s --start-period=60s \
  CMD python -c "import urllib.request,os; urllib.request.urlopen('http://127.0.0.1:%s/%s' % (os.environ['PORT'], 'health' if os.environ['SERVICE']=='api' else '_stcore/health'))"

CMD if [ "$SERVICE" = "api" ]; then \
      uvicorn api.main:app --host 0.0.0.0 --port "$PORT"; \
    else \
      streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port "$PORT" \
        --server.headless true --browser.gatherUsageStats false; \
    fi
