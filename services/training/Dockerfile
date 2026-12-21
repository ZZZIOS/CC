FROM python:3.11.9-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/survnas

WORKDIR /app

RUN groupadd --gid 10001 survnas \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin survnas \
    && mkdir -p /artifacts \
    && chown -R 10001:10001 /artifacts

COPY requirements.txt ./requirements.txt
RUN pip install --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple -r requirements.txt

COPY survnas_training ./survnas_training
COPY survival ./survival
COPY search_algorithm ./search_algorithm
COPY search_space ./search_space

RUN mkdir -p /usr/local/lib/python3.11/site-packages/pycox/datasets/data \
    && chown -R 10001:10001 /usr/local/lib/python3.11/site-packages/pycox/datasets/data

ENV ARTIFACT_ROOT=/artifacts
USER 10001:10001
CMD ["python", "-m", "survnas_training.train"]
