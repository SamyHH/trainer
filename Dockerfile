FROM python:3.8.6-buster

# Set environment variables
ENV LOCAL_REGISTRY_PATH=/root/.trainer/mlops/model

COPY trainer/api trainer/api
COPY trainer/__init__.py trainer/__init__.py
COPY trainer/params.py trainer/params.py
COPY api_requirements.txt requirements.txt
COPY setup.py setup.py

RUN pip install --upgrade pip
RUN pip install .

# Create the directory structure
RUN mkdir -p $LOCAL_REGISTRY_PATH

CMD uvicorn trainer.api.fast:app --host 0.0.0.0 --port $PORT
