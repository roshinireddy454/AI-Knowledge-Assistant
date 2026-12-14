FROM python:3.12-slim

WORKDIR /app

# Some transitive dependencies (chromadb's) may need to compile if no prebuilt
# wheel matches this exact platform/Python combo — cheap insurance to include.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY static ./static

# Created here so the app has somewhere to write even before a volume is mounted.
RUN mkdir -p data/documents data/chroma

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
