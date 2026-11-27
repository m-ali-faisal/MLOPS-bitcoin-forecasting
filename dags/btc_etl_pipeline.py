from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
import requests
import logging

import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from etl_fetch import fetch_and_engineer_data
from train_forecast import train_and_evaluate

logger = logging.getLogger(__name__)

# Default arguments for the DAG
default_args = {
    'owner': 'mlops_team',
    'depends_on_past': False,
    'start_date': datetime(2023, 1, 1),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

# Define the DAG
with DAG(
    'btc_daily_etl_and_training',
    default_args=default_args,
    description='Daily BTC data fetch, model training',
    schedule_interval='@daily', # Runs once a day
    catchup=False, # Don't run past dates
    tags=['mlops', 'bitcoin', 'sarimax'],
) as dag:

    # Task 1: Fetch Data
    def fetch_data_task():
        logger.info("Airflow Task: Fetchin data...")
        fetch_and_engineer_data()

    # Task 2: Train Model
    def train_model_task():
        logger.info("Airflow Task: Trainin model...")
        metrics = train_and_evaluate()
        logger.info(f"Training complete. Metrics: {metrics}")

    # Task 3: Trigger API Reload
    def trigger_api_reload_task():
        logger.info("Airflow Task: Triggering Flask API model reload...")
        # 'flask-api' is the service name in docker-compose.yml
        api_url = "http://flask-api:5000/reload-model"
        try:
            response = requests.post(api_url, timeout=10)
            response.raise_for_status()
            logger.info(f"API Reload successful: {response.json()}")
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to trigger API reload: {e}")
            raise

    # Define Task Dependencies (The "Graph")
    task_fetch = PythonOperator(
        task_id='fetch_data',
        python_callable=fetch_data_task,
    )

    task_train = PythonOperator(
        task_id='train_sarimax_model',
        python_callable=train_model_task,
    )

    task_reload = PythonOperator(
        task_id='trigger_api_reload',
        python_callable=trigger_api_reload_task,
    )

    # Execution Order: Fetch -> Train -> Reload
    task_fetch >> task_train >> task_reload