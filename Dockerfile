FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MLFLOW_DISABLE_AGENT_HINT=1 CHURN360_HOME=/state
WORKDIR /app
COPY requirements-api.txt constraints.txt ./
RUN pip install --no-cache-dir -c constraints.txt -r requirements-api.txt
COPY src ./src
ENV HOME=/tmp
USER 10001
EXPOSE 8000
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
