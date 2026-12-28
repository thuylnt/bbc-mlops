FROM python:3.11-slim

# Same MLflow version as requirements.txt, so that the client and the server agree.
RUN pip install --no-cache-dir mlflow==3.18.1

WORKDIR /mlflow
EXPOSE 5000
