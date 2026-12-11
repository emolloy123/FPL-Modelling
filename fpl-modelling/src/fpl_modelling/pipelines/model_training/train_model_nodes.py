import typing as tp 
import pandas as pd 
import sklearn 
import mlflow
from .utils import flatten_model_config_for_mlflow
def train_model(X_train: pd.DataFrame, y_train: pd.DataFrame, pipeline: sklearn.pipeline.Pipeline, 
                predicting_gameweek: int, model_config = None, model_num = None, mlflow_tracking_uri: str = None):

    if mlflow_tracking_uri:
        mlflow.set_tracking_uri(mlflow_tracking_uri)
        mlflow.set_experiment(f"gameweek_{predicting_gameweek}")
        
    pipeline.fit(X_train, y_train)

    if mlflow_tracking_uri:
        with mlflow.start_run(run_name="fpl_model_training") as run:

            mlflow.log_params(flatten_model_config_for_mlflow(model_config, model_num))

            # Log training context
            mlflow.log_params({
                "predicting_gameweek": predicting_gameweek,
                "n_train_samples": len(X_train),
                "train_gameweeks": f"1-{predicting_gameweek - 1}",
            })

            model_info = mlflow.sklearn.log_model(
                sk_model=pipeline,
                artifact_path="model",
                registered_model_name=f"model_gameweek_{predicting_gameweek}",
            )
    
        run_info = run.info.run_id
    else:
        run_info = ""  # Kedro can't save None; downstream checks `if mlflow_run_id:`
    return pipeline, run_info
