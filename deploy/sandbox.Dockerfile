# The image learner code runs in. Build it with deploy/build-sandbox.sh.
# Nothing is copied unless it is named here. Keep challenge files, graders,
# editorials, checkpoints and the database out: learners can read all of /app.
FROM python:3.12-slim

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --no-compile -r /tmp/requirements.txt && rm /tmp/requirements.txt

ENV PYTHONPATH=/app/backend HOME=/tmp MPLCONFIGDIR=/tmp/mpl HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 \
    PYTHONDONTWRITEBYTECODE=1 CIRCUIT_JOB_DIR=/job
# Never set PYTHONUNBUFFERED here. Under gVisor it silently cuts output at 64 KB.

COPY backend/circuit_api/__init__.py \
     backend/circuit_api/foundation_model.py \
     backend/circuit_api/hooks.py \
     backend/circuit_api/investigation.py \
     backend/circuit_api/lens.py \
     backend/circuit_api/model.py \
     backend/circuit_api/palindrome.py \
     backend/circuit_api/palindrome_data.py \
     backend/circuit_api/research.py \
     backend/circuit_api/tools.py \
     /app/backend/circuit_api/
COPY worker/entrypoint.py worker/research_entrypoint.py worker/investigation_entrypoint.py worker/warm.py /app/worker/
COPY deploy/sandbox-start.sh /app/start

# Compile once and build the font cache once, because the file system is read-only later.
RUN python -m compileall -q /usr/local/lib/python3.12 /app; \
    MPLCONFIGDIR=/app/mpl python -c "import matplotlib.font_manager" && chmod -R a+rX /app && chmod 755 /app/start

ENTRYPOINT ["/app/start"]
