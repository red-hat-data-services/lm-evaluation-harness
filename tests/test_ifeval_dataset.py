from pathlib import Path
from unittest.mock import patch

from lm_eval.api.task import ConfigurableTask
from lm_eval.utils import load_yaml_config


def test_ifeval_online_loader_uses_pinned_source_revision(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("HF_DATASETS_OFFLINE", raising=False)
    task_path = Path(__file__).parents[1] / "lm_eval/tasks/ifeval/ifeval.yaml"
    config = load_yaml_config(yaml_path=task_path, mode="simple")
    task = ConfigurableTask.__new__(ConfigurableTask)
    task.DATASET_PATH = config["dataset_path"]
    task.DATASET_NAME = config["dataset_name"]

    with patch("lm_eval.api.task.datasets.load_dataset") as load_dataset:
        task.download(config.get("dataset_kwargs"))

    load_dataset.assert_called_once_with(
        path="google/IFEval",
        name=None,
        revision="966cd89545d6b6acfd7638bc708b98261ca58e84",
    )
