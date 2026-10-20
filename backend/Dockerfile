FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

RUN pip install fastapi "uvicorn[standard]" "sqlalchemy>=2" pydantic pydantic-settings pyjwt \
    "passlib[bcrypt]" python-multipart alembic pypdf python-docx numpy

COPY app ./app
COPY alembic ./alembic
COPY alembic.ini ./

RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/api/health', timeout=3)"

CMD ["sh", "-c", "alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port 8000"]
