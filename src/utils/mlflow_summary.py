import mlflow
from mlflow import MlflowClient

from src.data.loader import load_config

config = load_config()
mlflow.set_tracking_uri(config["mlflow_uri"])
client = MlflowClient()

experiment = client.get_experiment_by_name(config["mlflow_experiment"])
runs = client.search_runs([experiment.experiment_id])
print(f"{len(runs)} runs in experiment '{config['mlflow_experiment']}':")
for run in runs:
    print("  ", run.data.tags["mlflow.runName"])

for model in client.search_registered_models():
    query = f"name='{model.name}'"
    versions = [v.version for v in client.search_model_versions(query)]
    print(f"Registered model: {model.name}, versions: {versions}")
