# ==========================================
# STAGE 1: Builder (Installs dependencies)
# ==========================================
FROM python:3.12-slim AS builder

WORKDIR /app

# Copy only requirements first to leverage Docker layer caching.
# If requirements.txt doesn't change, Docker skips the heavy pip install step!
COPY requirements.txt .

# Install dependencies into a specific prefix directory
RUN pip install --no-cache-dir --only-binary=scikit-learn --prefix=/install -r requirements.txt

# ==========================================
# STAGE 2: Production (Final lightweight image)
# ==========================================
FROM python:3.12-slim

WORKDIR /app

# Security Best Practice: Create a non-root user
RUN groupadd -r appuser && useradd -r -g appuser appuser

# Copy ONLY the installed packages from the builder stage
COPY --from=builder /install /usr/local

# Copy the actual application code
COPY app.py .

# Change ownership of the app directory to the non-root user
RUN chown -R appuser:appuser /app

# Switch to the non-root user
USER appuser

EXPOSE 5000

# Use Gunicorn for production. 3 workers is a good starting point.
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "3", "--timeout", "120", "app:app"]