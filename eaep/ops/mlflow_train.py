from pathlib import Path
import json,sys
from eaep.ops.release import trusted_ml_candidate,digest
def register(root):
    import mlflow,mlflow.sklearn,numpy as np,pandas as pd
    from mlflow import MlflowClient
    from mlflow.models import infer_signature
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{root/'tracking.db'}");mlflow.set_experiment("eaep-local")
    report,bundle=trusted_ml_candidate()
    example=pd.DataFrame([{"text":"Cannot access account","age_hours":2.0,"retries":1}])
    with mlflow.start_run(run_name=report["model_version"]):
        mlflow.log_params({"model_version":report["model_version"],"threshold":report["threshold"],"dataset_sha256":report["dataset_sha256"],"source_artifact_sha256":report["artifact_sha256"],"training_sha256":digest("eaep/ml/train.py"),**report["dependencies"]})
        mlflow.log_metrics({k:report["held_out_metrics"][k] for k in ("precision","recall","macro_f1")})
        mlflow.log_artifact("reports/ml_baseline.json")
        mlflow.set_tags({"scope":"synthetic_lab","production_approved":"false"})
        x=mlflow.sklearn.log_model(sk_model=bundle["model"],name="urgency-model",serialization_format="skops",skops_trusted_types=["sklearn.calibration._CalibratedClassifier","sklearn.calibration._SigmoidCalibration","sklearn.model_selection._split.StratifiedKFold"],signature=infer_signature(example,bundle["model"].predict(example)),input_example=example)
        reg=mlflow.register_model(x.model_uri,"eaep-ticket-urgency")
    uri=f"models:/eaep-ticket-urgency/{reg.version}"
    restored=mlflow.sklearn.load_model(uri)
    if not np.allclose(bundle["model"].predict_proba(example),restored.predict_proba(example)):raise ValueError("Registry reload mismatch")
    client=MlflowClient();client.set_model_version_tag("eaep-ticket-urgency",str(reg.version),"production_approved","false");client.set_registered_model_alias("eaep-ticket-urgency","lab_candidate",str(reg.version))
    result={"name":"eaep-ticket-urgency","version":str(reg.version),"uri":uri,"artifact_sha256":report["artifact_sha256"],"production_approved":False}
    Path("reports/mlflow_registry.json").write_text(json.dumps(result,indent=2));return result
if __name__=="__main__":print(register(sys.argv[1] if len(sys.argv)>1 else "artifacts/mlflow"))
