FROM python:3.12-slim

WORKDIR /app

# Only numpy needed at ranking time (embeddings pre-computed offline)
RUN pip install --no-cache-dir numpy>=1.24

COPY rank.py .
COPY data/ data/

CMD ["python", "rank.py"]
