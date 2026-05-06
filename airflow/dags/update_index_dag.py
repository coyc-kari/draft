"""Airflow DAG: periodically index pending sources."""

from __future__ import annotations

from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator


with DAG(
    dag_id="update_index_dag",
    start_date=datetime(2025, 1, 1),
    schedule_interval="*/5 * * * *",
    catchup=False,
) as dag:
    BashOperator(
        task_id="index_pending_sources",
        bash_command="python pipeline.py index --all",
    )
