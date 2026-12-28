FROM python:3.12.4-slim

WORKDIR /app

# Install dependencies
COPY api/requirements.txt ./requirements.txt

RUN pip install --no-cache-dir -r requirements.txt

# Copy API source code
COPY api/ ./api/

# Copy trained pipeline
COPY artifacts/extratrees_final_pipeline.pkl ./artifacts/
COPY artifacts/training_metadata.json ./artifacts/

# Expose API port
EXPOSE 8000

# Start API
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]