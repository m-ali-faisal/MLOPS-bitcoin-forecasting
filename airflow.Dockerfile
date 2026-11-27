# Extend the official Airflow image
FROM apache/airflow:2.7.0

USER airflow

RUN pip install --no-cache-dir \
    "pandas>=2.1.0" \
    "yfinance>=0.2.28" \
    "statsmodels>=0.14.0" \
    "scikit-learn>=1.3.0" \
    "requests>=2.31.0"