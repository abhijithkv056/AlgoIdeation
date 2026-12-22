FROM python:3.12-slim

ENV TZ=Asia/Kolkata \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RUN_ENV=server

WORKDIR /app
COPY pyproject.toml .
RUN pip install --no-cache-dir -e .

COPY src/ src/
COPY scripts/ scripts/

CMD ["python", "scripts/run_live.py"]
