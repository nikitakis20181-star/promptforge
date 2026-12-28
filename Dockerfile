FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY promptforge ./promptforge
RUN pip install --no-cache-dir . && useradd -r app && mkdir /data && chown app /data
USER app
ENV PROMPTFORGE_DB=/data/promptforge.db
EXPOSE 8000
# One worker only: runs execute inside the web process.
CMD ["uvicorn", "promptforge.api:app", "--host", "0.0.0.0", "--port", "8000"]
