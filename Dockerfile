FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update \
    && apt-get install --no-install-recommends -y graphviz \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE ./
COPY syndoku ./syndoku
COPY run_backtrack.py ./

RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir .

RUN useradd --create-home --uid 10001 syndoku \
    && chown -R syndoku:syndoku /app
USER syndoku

ENTRYPOINT ["python", "run_backtrack.py"]
CMD ["--help"]
