from __future__ import annotations

from datetime import datetime, timedelta

try:
    from airflow import DAG
    from airflow.operators.bash import BashOperator
except Exception:  # pragma: no cover - optional dependency
    DAG = None
    BashOperator = None

dag = None


if DAG is not None and BashOperator is not None:
    default_args = {
        "owner": "surggraph",
        "depends_on_past": False,
        "retries": 1,
        "retry_delay": timedelta(minutes=3),
    }

    with DAG(
        dag_id="surggraph_pipeline_dag",
        default_args=default_args,
        description="End-to-end robotic surgery telemetry pipeline",
        start_date=datetime(2025, 1, 1),
        catchup=False,
        schedule="@hourly",
        tags=["surggraph", "telemetry", "ml"],
    ) as dag:
        run_pipeline = BashOperator(
            task_id="run_pipeline",
            bash_command="cd /opt/airflow && python -m surggraph_pipeline.scripts.run_pipeline",
        )

        export_dbt_sources = BashOperator(
            task_id="export_dbt_sources",
            bash_command="cd /opt/airflow && python -m surggraph_pipeline.scripts.export_dbt_sources",
        )

        run_dbt = BashOperator(
            task_id="run_dbt_models",
            bash_command="cd /opt/airflow/surggraph_pipeline/dbt && dbt run --profiles-dir .",
        )

        run_pipeline >> export_dbt_sources >> run_dbt
