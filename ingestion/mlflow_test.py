
import mlflow

mlflow.set_experiment("DocuMind-RAG")

with mlflow.start_run(run_name="first_test"):

    mlflow.log_param("embedding_model", "all-MiniLM-L6-v2")
    mlflow.log_param("chunk_size", 500)
    mlflow.log_param("reranking", True)

    mlflow.log_metric("retrieval_latency", 0.45)
    mlflow.log_metric("answer_quality", 1.0)

    print("First MLflow experiment logged successfully!")
