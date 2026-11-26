FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# One process: the pilot rate limiter is in memory. Move it to Redis before scaling out.
CMD gunicorn -w 1 --threads 8 --timeout 15 -b 0.0.0.0:${PORT:-8000} app:app
