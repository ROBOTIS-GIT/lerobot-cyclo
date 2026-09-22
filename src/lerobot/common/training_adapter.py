"""Optional dataset adapters and portable JSON artifacts for offline training."""

import json
import os
import tempfile
from dataclasses import dataclass
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any, Protocol


@dataclass
class TrainingAdapterConfig:
    name: str = ""
    config_path: Path | None = None
    resolved: dict[str, Any] | None = None


@dataclass
class AdaptedTrainingData:
    train_dataset: Any
    eval_dataset: Any
    resolved: dict[str, Any]
    artifacts: dict[str, Any]


class TrainingAdapter(Protocol):
    def validate_config(self, cfg) -> None: ...
    def prepare(self, train_dataset, eval_dataset, cfg) -> AdaptedTrainingData: ...
    def validate_policy(self, cfg, preprocessor, postprocessor) -> None: ...


def _collective_result(accelerator, operation):
    """Report adapter errors on every rank before entering model collectives."""
    result, error = None, None
    try:
        result = operation()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    errors = [error]
    if accelerator.num_processes > 1:
        from accelerate.utils import gather_object

        errors = gather_object(errors)
    if any(errors):
        raise ValueError("Training adapter failed: " + "; ".join(dict.fromkeys(e for e in errors if e)))
    return result


def _require_rank_agreement(accelerator, value):
    signature = json.dumps(value, sort_keys=True, allow_nan=False)
    if accelerator.num_processes > 1:
        from accelerate.utils import gather_object

        if len(set(gather_object([signature]))) != 1:
            raise ValueError("Training adapter settings differ between distributed ranks")


def load_training_adapter(cfg, accelerator):
    def load():
        spec = cfg.training_adapter
        if cfg.resume and cfg.checkpoint_path:
            saved_path = Path(cfg.checkpoint_path) / "pretrained_model/train_config.json"
            saved = json.loads(saved_path.read_text()).get("training_adapter")
            if saved:
                if spec is None or spec.name != saved["name"] or spec.resolved != saved.get("resolved"):
                    raise ValueError("Cannot disable or change a saved training adapter during resume")
            elif spec is not None:
                raise ValueError("Cannot add a training adapter while resuming an unadapted run")
        if spec is None:
            return None
        from accelerate.utils import DistributedType

        if accelerator.distributed_type not in (
            DistributedType.NO,
            DistributedType.MULTI_CPU,
            DistributedType.MULTI_GPU,
        ):
            raise ValueError("Training adapters currently support single-process and DDP training only")
        matches = list(entry_points(group="lerobot.training_adapters", name=spec.name))
        if len(matches) != 1:
            raise ValueError(f"Expected one installed training adapter {spec.name!r}, found {len(matches)}")
        adapter = matches[0].load()()
        adapter.validate_config(cfg)
        return adapter

    adapter = _collective_result(accelerator, load)
    # Even enabled/disabled disagreement must fail before ranks take different
    # paths through prepare_training_data's collectives.
    _require_rank_agreement(accelerator, cfg.training_adapter.name if cfg.training_adapter else None)
    return adapter


def prepare_training_data(adapter, train_dataset, eval_dataset, cfg, accelerator):
    if adapter is None:
        return train_dataset, eval_dataset

    def prepare():
        result = adapter.prepare(train_dataset, eval_dataset, cfg)
        validate_artifacts(result.artifacts)
        json.dumps([result.resolved, result.artifacts], sort_keys=True, allow_nan=False)
        return result

    result = _collective_result(accelerator, prepare)
    _require_rank_agreement(accelerator, [result.resolved, result.artifacts])
    cfg.training_adapter.resolved = result.resolved
    cfg._training_adapter_artifacts = result.artifacts
    cfg._training_adapter_writer = accelerator.is_main_process
    return result.train_dataset, result.eval_dataset


def validate_training_policy(adapter, cfg, preprocessor, postprocessor, accelerator):
    if adapter is not None:
        _collective_result(accelerator, lambda: adapter.validate_policy(cfg, preprocessor, postprocessor))


def validate_artifacts(artifacts):
    reserved = {"config.json", "train_config.json", "adapter_config.json", "processor_config.json"}
    if not isinstance(artifacts, dict):
        raise ValueError("Training artifacts must be a filename-to-JSON mapping")
    for name, value in artifacts.items():
        if (
            not isinstance(name, str)
            or Path(name).name != name
            or "\\" in name
            or not name.endswith(".json")
            or name.startswith(".")
            or name in reserved
            or name.startswith(("policy_", "processor", "step_", "model."))
        ):
            raise ValueError(f"Reserved or invalid training artifact filename: {name!r}")
        json.dumps(value, allow_nan=False)


def save_training_artifacts(cfg, directory):
    artifacts = getattr(cfg, "_training_adapter_artifacts", {})
    if not getattr(cfg, "_training_adapter_writer", True):
        return
    if cfg.training_adapter is not None and not artifacts:
        raise ValueError("Training adapter has not prepared checkpoint artifacts")
    validate_artifacts(artifacts)
    for name, value in artifacts.items():
        target = Path(directory) / name
        if target.is_symlink():
            raise ValueError(f"Refusing symlink training artifact: {target}")
        if target.exists() and json.loads(target.read_text()) != value:
            raise ValueError(f"Refusing conflicting training artifact: {target}")
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=directory, suffix=".tmp", delete=False) as stream:
                temporary = stream.name
                json.dump(value, stream, indent=2, allow_nan=False)
                stream.write("\n")
            os.replace(temporary, target)
        finally:
            if temporary and os.path.exists(temporary):
                os.unlink(temporary)
