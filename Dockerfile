FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_DIR=/app/models

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir .

# The trained model files (flower_model.keras, class_names.json, config.yaml) live in models/.
COPY models ./models

EXPOSE 8000
CMD ["uvicorn", "flower_classifier.flower_web:app", "--host", "0.0.0.0", "--port", "8000"]
