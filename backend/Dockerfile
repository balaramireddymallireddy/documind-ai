FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

RUN pip install fastapi "uvicorn[standard]" "sqlalchemy>=2" "psycopg[binary]" pydantic pydantic-settings pyjwt \
    "passlib[bcrypt]" python-multipart alembic pypdf python-docx numpy

COPY app ./app
COPY alembic ./alembic
COPY alembic.ini ./

# The uploads volume is mounted at /data/uploads. Docker creates an empty
# named volume's mountpoint as root when the image has no directory there, so
# the non-root user could not create docstore/ and the app would crash on
# startup. Create the directory in the image and hand it to appuser.
RUN useradd -m appuser \
    && mkdir -p /data/uploads \
    && chown -R appuser /app /data/uploads
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/api/ready', timeout=3)"

# Behind the bundled nginx proxy, trust its forwarded client address so the
# per-IP rate limiter sees real clients rather than the proxy container.
# exec: uvicorn becomes PID 1 so `docker stop` delivers SIGTERM to it and
# in-flight requests drain, instead of being killed after the grace period.
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --proxy-headers --forwarded-allow-ips=*"]
