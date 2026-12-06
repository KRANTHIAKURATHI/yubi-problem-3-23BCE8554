FROM python:3.11.11-slim@sha256:081075da77b2b55c23c088251026fb69a7b2bf92471e491ff5fd75c192fd38e5

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY pyproject.toml ./
RUN pip install --no-cache-dir \
    numpy==2.1.3 pytest==8.3.4 \
    iniconfig==2.3.1 packaging==26.4 pluggy==1.7.0
COPY src ./src
COPY tests ./tests
RUN python -m compileall -q src tests

CMD ["sh", "-c", "python -m pytest -q && python -m src.main --steps 10000"]
