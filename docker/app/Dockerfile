FROM python:3.12-slim

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY requirements.txt ./

# The pipeline and API deliberately run on CPU in Compose. Installing the
# CPU-only wheel keeps the image independent from the host CUDA toolchain.
RUN python -m pip install --index-url https://download.pytorch.org/whl/cpu torch \
    && python -m pip install -r requirements.txt

RUN useradd --create-home --uid 10001 app \
    && mkdir -p /home/app/.cache/huggingface \
    && chown -R app:app /home/app

COPY --chown=app:app src ./src

USER app

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
