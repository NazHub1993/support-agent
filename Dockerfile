# 1. Start from a small official Python image (Linux + Python 3.13)
FROM python:3.13-slim

# 2. Python settings: no .pyc files, print logs immediately
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1

# 3. All our files go under /app inside the container
WORKDIR /app

# 4. Install dependencies FIRST (separate step = faster rebuilds, explained below)
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

# 5. Copy the application code
COPY backend/ backend/
COPY frontend/ frontend/

# 6. Make "import support_agent" work (replaces the -e line we deleted)
ENV PYTHONPATH=/app/backend/src

# 7. Run from backend/, like you do locally
WORKDIR /app/backend

# 8. Run as a normal user, not root (good security practice)
RUN useradd --create-home appuser
USER appuser

# 9. Document the port and add a health check using your /api/health route
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')" || exit 1

# 10. Start the server; 0.0.0.0 = accept connections from outside the container
CMD ["python", "-m", "uvicorn", "server:api", "--host", "0.0.0.0", "--port", "8000"]