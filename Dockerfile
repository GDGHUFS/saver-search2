FROM python:3.12-slim

ARG TORCH_VERSION=2.12.1
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/saver/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/home/saver/.cache/huggingface

WORKDIR /app

COPY requirements.txt .

RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install \
        --no-cache-dir \
        --index-url "${TORCH_INDEX_URL}" \
        "torch==${TORCH_VERSION}" \
    && python -m pip install --no-cache-dir -r requirements.txt \
    && useradd --create-home --uid 10001 saver \
    && mkdir -p /home/saver/.cache/huggingface \
    && chown -R saver:saver /home/saver

COPY --chown=saver:saver src ./src

USER saver

EXPOSE 5055

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "5055"]
