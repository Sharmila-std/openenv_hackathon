FROM python:3.11-slim

# Metadata
LABEL name="cognitiveops-rl"
LABEL version="1.0.0"
LABEL description="RL Environment for Enterprise Cognitive Workflows"

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (required for HF Spaces)
RUN useradd -m -u 1000 appuser

WORKDIR /app

# Install Python deps first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY environment/ ./environment/
COPY static/ ./static/
COPY server.py .
COPY openenv.yaml .
COPY inference.py .

# Change ownership
RUN chown -R appuser:appuser /app
USER appuser

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:7860/health || exit 1

EXPOSE 7860

CMD ["python", "server.py"]
