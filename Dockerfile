# One image for the API and, later, the batch jobs (a different command): the same code serves and trains.
FROM python:3.13-slim

WORKDIR /app

# As long as requirements.txt does not change, it rebuilds in seconds instead of reinstalling everything.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY configs configs
COPY src src

# Run as user for security
RUN useradd --create-home app
USER app

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
