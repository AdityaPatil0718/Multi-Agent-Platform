FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY requirements.txt ./
RUN pip install -r requirements.txt
COPY agentic_platform ./agentic_platform
COPY mcp_servers ./mcp_servers
COPY frontend ./frontend
EXPOSE 8000
CMD ["uvicorn", "agentic_platform.main:app", "--host", "0.0.0.0", "--port", "8000"]
