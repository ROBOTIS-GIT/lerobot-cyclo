"""Generic adapter hooks do not depend on Cyclo or any model weights."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lerobot.common import training_adapter as hooks


def test_disabled_adapter_is_identity():
    acc = SimpleNamespace(num_processes=1)
    cfg = SimpleNamespace(training_adapter=None, resume=False)
    assert hooks.load_training_adapter(cfg, acc) is None
    a, b = object(), object()
    assert hooks.prepare_training_data(None, a, b, cfg, acc) == (a, b)


@pytest.mark.parametrize("entries", [[], [object(), object()]], ids=["missing", "duplicate"])
def test_adapter_requires_one_registration(monkeypatch, entries):
    utils = pytest.importorskip("accelerate.utils")
    acc = SimpleNamespace(num_processes=1, distributed_type=utils.DistributedType.NO)
    cfg = SimpleNamespace(training_adapter=hooks.TrainingAdapterConfig(name="test"), resume=False)
    monkeypatch.setattr(hooks, "entry_points", lambda **kwargs: entries)
    with pytest.raises(ValueError, match="Expected one installed"):
        hooks.load_training_adapter(cfg, acc)


@pytest.mark.parametrize(
    "name",
    [
        "../outside.json",
        "config.json",
        "train_config.json",
        "step_a.json",
        "policy_preprocessor.json",
        "model.safetensors",
        "/abs.json",
        "a\\b.json",
    ],
)
def test_artifacts_cannot_overwrite_core_files_or_escape(name):
    with pytest.raises(ValueError):
        hooks.validate_artifacts({name: {}})


def test_artifact_writer_atomicity_conflict_and_main_rank(tmp_path, monkeypatch):
    cfg = SimpleNamespace(
        training_adapter=hooks.TrainingAdapterConfig(name="test"),
        _training_adapter_artifacts={"extra.json": {"channels": ["a"]}},
        _training_adapter_writer=False,
    )
    hooks.save_training_artifacts(cfg, tmp_path)
    assert not list(tmp_path.iterdir())
    cfg._training_adapter_writer = True
    hooks.save_training_artifacts(cfg, tmp_path)
    assert json.loads((tmp_path / "extra.json").read_text()) == {"channels": ["a"]}
    cfg._training_adapter_artifacts["extra.json"] = {"channels": ["b"]}
    with pytest.raises(ValueError, match="conflicting"):
        hooks.save_training_artifacts(cfg, tmp_path)
    cfg._training_adapter_artifacts = {"another.json": {}}
    monkeypatch.setattr(hooks.os, "replace", Mock(side_effect=OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        hooks.save_training_artifacts(cfg, tmp_path)
    assert not list(tmp_path.glob("*.tmp"))
    assert not (tmp_path / "another.json").exists()


def test_resume_cannot_disable_or_replace_adapter(tmp_path):
    saved = tmp_path / "pretrained_model"
    saved.mkdir()
    (saved / "train_config.json").write_text(
        json.dumps({"training_adapter": {"name": "test", "resolved": {}}})
    )
    cfg = SimpleNamespace(training_adapter=None, resume=True, checkpoint_path=tmp_path)
    with pytest.raises(ValueError, match="Cannot disable"):
        hooks.load_training_adapter(cfg, SimpleNamespace(num_processes=1))


def test_fsdp_is_rejected_before_loading_extension():
    utils = pytest.importorskip("accelerate.utils")
    acc = SimpleNamespace(num_processes=1, distributed_type=utils.DistributedType.FSDP)
    cfg = SimpleNamespace(training_adapter=hooks.TrainingAdapterConfig(name="test"), resume=False)
    with pytest.raises(ValueError, match="single-process and DDP"):
        hooks.load_training_adapter(cfg, acc)


def test_checkpoint_and_hub_share_artifact_save_path(tmp_path, monkeypatch):
    from lerobot.common import train_utils
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.policies import pretrained
    from lerobot.policies.act.configuration_act import ACTConfig

    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id="test/data"),
        policy=ACTConfig(device="cpu"),
        training_adapter=hooks.TrainingAdapterConfig(name="test", resolved={}),
    )
    cfg._training_adapter_artifacts = {"extra.json": {"channels": ["a", "b"]}}
    cfg.policy.repo_id = "test/model"

    def weights(path, **kwargs):
        path.mkdir(parents=True, exist_ok=True)
        (path / "model.safetensors").write_bytes(b"fixture")

    policy = SimpleNamespace(
        config=cfg.policy,
        save_pretrained=weights,
        generate_model_card=lambda *a, **k: SimpleNamespace(save=lambda p: None),
    )
    monkeypatch.setattr(train_utils, "save_training_state", lambda *a, **k: None)
    train_utils.save_checkpoint(tmp_path / "1", 1, cfg, policy, None)
    assert json.loads((tmp_path / "1/pretrained_model/extra.json").read_text()) == {"channels": ["a", "b"]}

    def upload(**kwargs):
        assert json.loads((kwargs["folder_path"] / "extra.json").read_text()) == {"channels": ["a", "b"]}
        return SimpleNamespace(repo_url=SimpleNamespace(url="https://example.invalid/model"))

    upload_mock = Mock(side_effect=upload)
    monkeypatch.setattr(
        pretrained,
        "HfApi",
        lambda: SimpleNamespace(
            create_repo=lambda **kwargs: SimpleNamespace(repo_id="test/model"), upload_folder=upload_mock
        ),
    )
    pretrained.PreTrainedPolicy.push_model_to_hub(policy, cfg)
    upload_mock.assert_called_once()
    upload_mock.reset_mock()
    training_state = Mock()
    monkeypatch.setattr(train_utils, "save_training_state", training_state)
    monkeypatch.setattr(hooks.os, "replace", Mock(side_effect=OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        train_utils.save_checkpoint(tmp_path / "failed", 2, cfg, policy, None)
    training_state.assert_not_called()
    assert not (tmp_path / "failed/pretrained_model/train_config.json").exists()
    with pytest.raises(OSError, match="disk full"):
        pretrained.PreTrainedPolicy.push_model_to_hub(policy, cfg)
    upload_mock.assert_not_called()


def test_distributed_mismatch_and_remote_error_are_reported(monkeypatch):
    utils = pytest.importorskip("accelerate.utils")
    acc = SimpleNamespace(num_processes=2)
    cfg = SimpleNamespace(training_adapter=hooks.TrainingAdapterConfig(name="test"))
    adapter = SimpleNamespace(
        prepare=lambda *args: hooks.AdaptedTrainingData([], None, {"x": 1}, {"extra.json": {}})
    )
    monkeypatch.setattr(utils, "gather_object", lambda obj: obj + ([None] if obj == [None] else ["other"]))
    with pytest.raises(ValueError, match="differ between"):
        hooks.prepare_training_data(adapter, [], None, cfg, acc)
    monkeypatch.setattr(utils, "gather_object", lambda obj: [None, "remote config error"])
    with pytest.raises(ValueError, match="remote config error"):
        hooks.prepare_training_data(adapter, [], None, cfg, acc)


def test_distributed_enabled_disabled_disagreement_cannot_skip_collectives(monkeypatch):
    utils = pytest.importorskip("accelerate.utils")
    acc = SimpleNamespace(num_processes=2)
    cfg = SimpleNamespace(training_adapter=None, resume=False)
    monkeypatch.setattr(utils, "gather_object", lambda obj: obj + ([None] if obj == [None] else ['"test"']))
    with pytest.raises(ValueError, match="differ between"):
        hooks.load_training_adapter(cfg, acc)
