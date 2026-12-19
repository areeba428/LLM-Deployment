"""Log the Qwen pyfunc model (+ LoRA adapter if present) to MLflow and register it.

  python mlflow/register_model.py                 # adapter from mlflow/adapter/ (falls back to base)
  python mlflow/register_model.py --base-only     # force the base model

What happens:
  * experiment "saffron-lora": one run with params/metrics from mlflow/adapter/training_summary.json
    (written by the Colab notebook: hyper-parameters, loss curve, eval metrics) when present
  * model logged with "models from code" (mlflow/qwen_pyfunc.py) + the adapter folder as an
    artifact + base model ID in model_config. The base weights are NOT copied.
  * registered as "qwen-restaurant-assistant"; the new version gets the alias "production"
    (and tags variant=lora|base, quantization=int8)
Needs a running tracking server (MLFLOW_TRACKING_URI, default http://localhost:5000).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.models import ModelSignature
from mlflow.types.schema import ColSpec, ParamSchema, ParamSpec, Schema

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ADAPTER_DIR = HERE / "adapter"

# Runtime requirements recorded with the model (torch is installed from the CPU index in the image).
PIP_REQUIREMENTS = ["mlflow==3.18.2", "transformers==5.27.1", "peft==0.22.0", "accelerate==1.16.0",
                    "torch==2.16.0", "pandas"]


def adapter_present() -> bool:
    return (ADAPTER_DIR / "adapter_config.json").exists() and any(ADAPTER_DIR.glob("adapter_model.*"))


def log_training_summary(summary_path: Path) -> None:
    """Replay the Colab training run (params, step-wise loss, eval metrics) into this MLflow run."""
    s = json.loads(summary_path.read_text())
    mlflow.log_params({k: v for k, v in s.get("params", {}).items()})
    for row in s.get("loss_history", []):
        for key in ("loss", "eval_loss"):
            if key in row:
                mlflow.log_metric(f"train/{key}", row[key], step=int(row.get("step", 0)))
    mlflow.log_metrics({f"eval/{k}": float(v) for k, v in s.get("eval_metrics", {}).items()})
    mlflow.log_artifact(str(summary_path), artifact_path="training")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-only", action="store_true")
    ap.add_argument("--if-missing", action="store_true",
                    help="do nothing if the alias already exists (idempotent start-up job in compose/k8s)")
    ap.add_argument("--name", default=os.getenv("REGISTERED_MODEL_NAME", "qwen-restaurant-assistant"))
    ap.add_argument("--alias", default=os.getenv("MODEL_ALIAS", "production"))
    ap.add_argument("--base-model", default=os.getenv("BASE_MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct"))
    args = ap.parse_args()

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    if args.if_missing:
        try:
            v = MlflowClient().get_model_version_by_alias(args.name, args.alias)
            print(f"{args.name}@{args.alias} already exists (version {v.version}); nothing to do.")
            return
        except mlflow.exceptions.MlflowException:
            pass  # not registered yet -> register below
    mlflow.set_experiment("saffron-lora")

    use_adapter = adapter_present() and not args.base_only
    variant = "lora" if use_adapter else "base"
    if not use_adapter:
        print(f"NOTE: no adapter in {ADAPTER_DIR} (or --base-only): registering the BASE model as a fallback.")

    signature = ModelSignature(
        inputs=Schema([ColSpec("string", "system_prompt"), ColSpec("string", "user_prompt")]),
        outputs=Schema([ColSpec("string")]),
        params=ParamSchema([ParamSpec("max_new_tokens", "long", 256)]),
    )
    with mlflow.start_run(run_name=f"qwen2.5-1.5b-{variant}-int8") as run:
        mlflow.set_tags({"variant": variant, "quantization": "int8", "base_model": args.base_model})
        summary = ADAPTER_DIR / "training_summary.json"
        if use_adapter and summary.exists():
            log_training_summary(summary)
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=str(HERE / "qwen_pyfunc.py"),
            artifacts={"adapter": str(ADAPTER_DIR)} if use_adapter else None,
            model_config={"base_model_id": args.base_model, "quantization": "int8"},
            signature=signature,
            # No input_example: MLflow would load the whole 1.5B model just to validate it.
            pip_requirements=PIP_REQUIREMENTS,
            registered_model_name=args.name,
        )
    client = MlflowClient()
    version = info.registered_model_version
    client.set_registered_model_alias(args.name, args.alias, version)
    client.set_model_version_tag(args.name, version, "variant", variant)
    print(f"Run {run.info.run_id}: registered {args.name} version {version} ({variant}), alias '{args.alias}'")
    print(f"Model URI: models:/{args.name}@{args.alias}")


if __name__ == "__main__":
    main()
