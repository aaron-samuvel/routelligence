FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY routelligence ./routelligence
COPY examples ./examples
COPY results/calibration.json ./results/calibration.json
RUN useradd -m rl && chown -R rl /app
USER rl
EXPOSE 8100
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import httpx,sys; sys.exit(httpx.get('http://127.0.0.1:8100/ready').status_code!=200)"
STOPSIGNAL SIGTERM
CMD ["python", "-m", "routelligence.app"]
