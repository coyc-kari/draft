"""Airflow DAG: scheduled evaluation run."""

from __future__ import annotations

from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator


with DAG(
    dag_id="evaluation_dag",
    start_date=datetime(2025, 1, 1),
    schedule_interval="@weekly",
    catchup=False,
) as dag:
    BashOperator(
        task_id="run_full_evaluation",
        bash_command="python -m src.evaluation.run_evaluation",
    )
