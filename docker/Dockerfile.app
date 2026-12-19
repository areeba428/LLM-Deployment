# syntax=docker/dockerfile:1
# Streamlit RAG app (+ ingestion job). Multi-stage: extra packages are installed into /opt/extra in the
# build stage and copied onto the shared base, so the torch layer from the base image is reused untouched.
ARG BASE_IMAGE=areeba428/saffron-base:latest

FROM ${BASE_IMAGE} AS build
USER root
COPY app/requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    grep -vE '^(transformers|numpy|requests|prometheus-client)==' /tmp/requirements.txt > /tmp/req.txt \
 && pip install --prefix=/opt/extra -r /tmp/req.txt

FROM ${BASE_IMAGE}
ENV PYTHONPATH=/opt/extra/lib/python3.12/site-packages:/workspace \
    PATH=/opt/extra/bin:/opt/venv/bin:/usr/local/bin:/usr/bin:/bin
COPY --from=build /opt/extra /opt/extra
COPY --chown=app:app app/ /workspace/app/
COPY --chown=app:app data/saffron_table_menu.pdf /workspace/data/saffron_table_menu.pdf
COPY --chown=app:app .streamlit/ /workspace/.streamlit/
EXPOSE 8501 9100
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
