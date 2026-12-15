FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml LICENSE README.md ./
COPY regdet ./regdet
RUN pip install --no-cache-dir --no-deps -e .
COPY scripts ./scripts
COPY dashboard ./dashboard
COPY prompts ./prompts
COPY config ./config
COPY gate ./gate
COPY data/banking77 ./data/banking77

# Run as a non-root user; only the reports folder needs to be writable.
RUN useradd --create-home --uid 10001 regdet && mkdir reports && chown regdet reports
USER regdet

EXPOSE 8501
# Default: the free, offline check. Secrets are passed at run time, never baked in.
CMD ["python", "scripts/ci_eval.py"]
