ARG BASE_IMAGE=python:3.11.2-slim-bullseye
FROM $BASE_IMAGE
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY prefixpages prefixpages
COPY scripts scripts
RUN python -c "import sys; assert sys.version_info[:3] == (3, 11, 2)" \
    && python -m compileall -q prefixpages scripts
USER 65534:65534
RUN python -B -m scripts.verify correction
CMD ["python", "-B", "-m", "scripts.verify"]
