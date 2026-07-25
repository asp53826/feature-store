FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY fs/ fs/
COPY pipelines/ pipelines/

ENV FS_ONLINE_STORE=sqlite:/data/online.db
ENV PYTHONPATH=/app
VOLUME /data

EXPOSE 8000
CMD ["uvicorn", "fs.serving:build_default_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
