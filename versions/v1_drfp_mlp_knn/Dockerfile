FROM --platform=linux/amd64 python:3.11-slim

WORKDIR /app

COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir --no-deps drfp==0.3.7

# copies every file in the repo: code, index, and ec_vocabulary.json if present
COPY . /app/

# fail the build rather than the evaluation if anything is wrong
RUN python -c "from model import Model; Model()" && \
    python -c "from drfp import DrfpEncoder; DrfpEncoder.encode(['CC(=O)OC>>CC(=O)O.CO'])"
