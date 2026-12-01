"""Regression tests for the SCROLLS/Qasper task loader."""

from lm_eval.tasks.scrolls.task import Qasper


def _process_doc(outputs):
    task = Qasper.__new__(Qasper)
    return task._process_doc(
        {
            "id": "paper-1",
            "pid": "paper-1",
            "input": "Is the result positive?\n\nPaper text.",
            "outputs": outputs,
        }
    )[0]


def test_qasper_normalizes_yes_no_answers_without_transformers_squad_module():
    assert _process_doc(["Yes."])["is_yes_no"] is True
    assert _process_doc([" no "])["is_yes_no"] is True


def test_qasper_rejects_mixed_yes_no_answers():
    assert _process_doc(["yes", "not sure"])["is_yes_no"] is False
