# One image for both parts of WinBack.
#   API:        docker run -p 8000:8000 -e DATABASE_URL="..." winback
#   Dashboard:  docker run -p 8501:8501 winback streamlit run dashboard.py --server.address=0.0.0.0
FROM python:3.13-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY scoring.py winback.py api.py dashboard.py load_db.py models.joblib scored_customers.csv ./
COPY figures ./figures

EXPOSE 8000 8501
CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT:-8000}"]
