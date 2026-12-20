FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY constraints.txt requirements/api-runtime.txt ./requirements/
RUN pip install -r requirements/api-runtime.txt -c requirements/constraints.txt

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .

COPY models/production ./model

ENV MODEL_DIR=/app/model \
    PERSISTENCE=disabled \
    DATABASE_URL=sqlite:////data/predictions.db \
    PORT=8080

RUN mkdir -p /data
EXPOSE 8080

CMD ["sh", "-c", "exec uvicorn asi_project.api.app:app --host 0.0.0.0 --port ${PORT}"]
