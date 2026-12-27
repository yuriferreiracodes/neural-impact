FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HOME=/models

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

# PyTorch is big and changes rarely, so it has its own layer.
RUN pip install --no-cache-dir torch==2.7.1

COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-dev.txt

# Pinned commits: the humanoid body (HumEnv) and the AI model code (Meta Motivo).
# "--no-deps" keeps the versions from requirements.txt.
RUN pip install --no-cache-dir --no-deps \
    "humenv @ git+https://github.com/facebookresearch/humenv.git@0548761a19b783c6a3548a14a8c4ea1ca35e94af" \
    "metamotivo @ git+https://github.com/facebookresearch/metamotivo.git@ff8dcc55cf58f766d365ab0be23a021a7e34d53d"

# Download the pre-trained weights once, at build time.
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('facebook/metamotivo-S-1', revision='24028c566016c909546124518d4927f0d39c4266', allow_patterns=['config.json', 'model.safetensors'])"
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('facebook/metamotivo-M-1', revision='6c2166638c1764489e55ca25bf323bf951963a2c', allow_patterns=['config.json', 'model.safetensors'])"
ENV HF_HUB_OFFLINE=1

COPY . .

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
