FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Helpful OS deps for numpy/pandas/matplotlib/pillow reliability
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gcc \
    libjpeg62-turbo-dev zlib1g-dev libpng-dev \
    libfreetype6-dev fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
RUN python -m spacy download en_core_web_sm

# Copy backend code + data
COPY . /app
RUN OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m data.etl.prepare_default_analysis

# Cloud Run provides $PORT; default locally to 8080
CMD ["sh", "-c", "exec uvicorn application.api_coordination.app:app --host 0.0.0.0 --port ${PORT:-8080}"]
