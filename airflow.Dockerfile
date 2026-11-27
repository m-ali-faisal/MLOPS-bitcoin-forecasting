
FROM apache/airflow:2.7.0-python3.10

USER airflow

RUN pip install --no-cache-dir \
    --default-timeout=300 \
    --retries=10 \
    "pandas==2.0.3" \
    "numpy==1.24.4" \
    "yfinance==0.2.54" \
    "statsmodels==0.14.0" \
    "scikit-learn==1.3.2" \
    "requests==2.31.0" \
    "curl_cffi==0.11.4" \
    "cffi==1.17.1"
