FROM python:3.12-slim-bookworm
RUN useradd --create-home --uid 1000 user
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir --no-deps drfp==0.3.7
COPY --chown=user:user . .
USER user
ENV OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
# fail the build, not the evaluation, if the model cannot load
RUN python /app/check.py
CMD ["python", "/app/predict.py", "--help"]
