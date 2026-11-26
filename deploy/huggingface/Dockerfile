# Hugging Face Space (Docker SDK) image: FastAPI backend + built React frontend on port 7860.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 \
    NUMBA_CACHE_DIR=/tmp/numba \
    HOME=/home/user

RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
 && pip install -r requirements.txt

COPY . .
RUN mkdir -p uploads samples weights && chown -R user:user /app
USER user

EXPOSE 7860
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
