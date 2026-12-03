# Serviço de avisos ao cuidador (serve.py): guarda os avisos só em memória.
FROM python:3.12-slim

WORKDIR /app
COPY serve.py .

ENV VIDASEGURA_HOST=0.0.0.0 \
    PYTHONUNBUFFERED=1
EXPOSE 8765
CMD ["python", "serve.py", "8765"]
