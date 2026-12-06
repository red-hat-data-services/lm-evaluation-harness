#!/usr/bin/env python3
"""LMEval adapter main entry point for evalhub.

Configuration is provided via a job spec JSON file (see `meta/job.json` for an example).
The callback_url in the job spec defines where status updates and results are sent.

Required environment variables:
- REGISTRY_URL: OCI registry URL

Optional environment variables:
- EVALHUB_MODE: ``k8s`` or ``local`` (default: k8s)
- EVALHUB_JOB_SPEC_PATH: path to the job spec JSON (defaults to ``/meta/job.json``); must resolve under ``/meta`` in k8s mode
- REGISTRY_USERNAME: Registry username (optional)
- REGISTRY_PASSWORD: Registry password/token (optional)

Offline / air-gapped clusters: The job file is read before ``lm_eval`` loads (see
``_seed_hf_offline_before_lm_eval_import``). The adapter uses top-level
``parameters.tokenizer`` when set. If it is omitted or blank, a staged ``/test_data/tokenizer``
may be used when a sibling folder under ``/test_data`` contains ``dataset_dict.json``. In either
case, when the tokenizer is a local path under ``/test_data`` and a staged dataset bundle is
present, the adapter enables Hugging Face offline mode and points its caches at ``/test_data`` so
asset resolution does not call the Hub. Explicit tokenizer values take precedence. You do not
need ``parameters.offline``.
"""

import json
import logging
import math
import mimetypes
import os
import re
import sys
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlparse

import requests
from evalhub.adapter import (
    DefaultCallbacks,
    EvaluationResult,
    FrameworkAdapter,
    JobCallbacks,
    JobPhase,
    JobResults,
    JobSpec,
    JobStatus,
    JobStatusUpdate,
    MessageInfo,
    OCIArtifactSpec,
)
from evalhub.adapter.auth import read_model_auth_key, resolve_model_credentials
from evalhub.adapter.config import EvalHubMode
from evalhub.adapter.mlflow import MlflowFileArtifact
from evalhub.adapter.settings import AdapterSettings
from evalhub.models import MetricSchema, ResultType


_TEST_DATA_DIR = "/test_data"
_JOB_SPEC_ALLOWED_ROOT = Path("/meta")


def _load_adapter_settings() -> AdapterSettings:
    """Resolve one runtime configuration for early job reads and the SDK."""
    # SDK 1.0.6 defaults to local; this entry point requires explicit local mode.
    os.environ.setdefault("EVALHUB_MODE", "k8s")
    return AdapterSettings.from_env()


def _get_lmeval_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("lm_eval")
    except PackageNotFoundError:
        return "unknown"


# Benchmarks whose HuggingFace datasets use custom loading scripts and require trust_remote_code.
# Remove an entry here once the dataset is converted to parquet on the Hub.
_BENCHMARKS_REQUIRING_REMOTE_CODE: frozenset[str] = frozenset(
    {
        "ethics_cm",
    }
)


def _needs_trust_remote_code(benchmark_id: str) -> bool:
    return benchmark_id in _BENCHMARKS_REQUIRING_REMOTE_CODE


# Benchmarks that intentionally execute model-generated Python through the
# Hugging Face code_eval metric. Keep this allow list narrow: image-level or
# user-provided HF_ALLOW_CODE_EVAL values must not enable execution for other
# EvalHub benchmarks.
_BENCHMARKS_REQUIRING_CODE_EXECUTION: frozenset[str] = frozenset(
    {
        "humaneval",
        "humaneval_instruct",
        "mbpp",
    }
)


def _needs_code_execution(benchmark_id: str) -> bool:
    return benchmark_id in _BENCHMARKS_REQUIRING_CODE_EXECUTION


@contextmanager
def _code_eval_environment(benchmark_id: str) -> Iterator[None]:
    """Enable Hugging Face code_eval only for explicitly allowed benchmarks."""
    env_name = "HF_ALLOW_CODE_EVAL"
    previous = os.environ.get(env_name)
    os.environ[env_name] = "1" if _needs_code_execution(benchmark_id) else "0"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(env_name, None)
        else:
            os.environ[env_name] = previous


def _resolve_job_spec_path_for_read(settings: AdapterSettings) -> Path | None:
    """Resolve the configured job spec path for either Kubernetes or local runtime."""
    path = settings.resolved_job_spec_path
    try:
        resolved = path.resolve()
    except (OSError, ValueError) as exc:
        print(f"WARNING: invalid job spec path {path!r}: {exc}", file=sys.stderr)
        return None
    # Settings default to k8s; enforce containment only in that mode.
    if settings.mode == EvalHubMode.K8S:
        try:
            allowed = _JOB_SPEC_ALLOWED_ROOT.resolve()
        except OSError:
            allowed = _JOB_SPEC_ALLOWED_ROOT
        if not resolved.is_relative_to(allowed):
            print(
                f"WARNING: job spec path {path!r} resolves to {resolved} "
                f"which is not under {allowed}; refusing to open",
                file=sys.stderr,
            )
            return None
    return resolved


def _read_job_spec_parameters(settings: AdapterSettings) -> dict[str, Any] | None:
    """Load top-level ``parameters`` object from the job spec JSON file.

    Return None for unreadable or malformed specs, and an empty dict when
    parameters are absent. In k8s mode (the default), only files whose resolved
    path stays under ``/meta``
    are opened (see ``EVALHUB_JOB_SPEC_PATH``). Local mode supports configured
    paths in local runtime job directories.
    """
    resolved = _resolve_job_spec_path_for_read(settings)
    if resolved is None:
        return None
    try:
        with open(resolved, encoding="utf-8") as f:
            spec = json.load(f)
    except FileNotFoundError:
        return None
    except PermissionError as exc:
        print(
            f"WARNING: permission denied reading job spec {resolved!r}: {exc}",
            file=sys.stderr,
        )
        return None
    except OSError as exc:
        print(
            f"WARNING: I/O error reading job spec {resolved!r}: {exc}", file=sys.stderr
        )
        return None
    except json.JSONDecodeError as exc:
        print(f"WARNING: invalid JSON in job spec {resolved!r}: {exc}", file=sys.stderr)
        return None
    except TypeError as exc:
        print(
            f"WARNING: unexpected type while parsing job spec {resolved!r}: {exc}",
            file=sys.stderr,
        )
        return None
    if not isinstance(spec, dict):
        return None
    if "parameters" not in spec:
        return {}
    parameters = spec["parameters"]
    if not isinstance(parameters, dict):
        print(
            f"WARNING: job spec parameters in {resolved!r} are not a JSON object",
            file=sys.stderr,
        )
        return None
    return parameters


def _extract_tokenizer_parameter(parameters: dict[str, Any]) -> str | None:
    """Tokenizer path or id from benchmark ``parameters.tokenizer`` (must match ``build_lmeval_config``).

    Only the top-level key is used—the same source as ``model_args["tokenizer"]``—so HF offline
    auto-detection never diverges from the tokenizer the adapter actually loads.
    """
    raw = parameters.get("tokenizer")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def _dataset_material_present_under_test_data(
    root_resolved: Path, tokenizer_resolved: Path
) -> bool:
    """True when a DatasetDict bundle (``dataset_dict.json``) exists beside the tokenizer path.

    Both paths must already be ``Path.resolve()`` results. Matches EvalHub ``/test_data`` sync:
    e.g. ``tokenizer/`` and ``allenai--ai2_arc--ARC-Easy/`` as direct children of the mount.
    """
    try:
        for child in root_resolved.iterdir():
            if not child.is_dir():
                continue
            try:
                cres = child.resolve()
            except OSError:
                continue
            if cres == tokenizer_resolved:
                continue
            if tokenizer_resolved.is_relative_to(cres):
                continue
            if (child / "dataset_dict.json").is_file():
                return True
    except OSError:
        return False

    return False


def _infer_auto_offline_from_local_test_data(
    parameters: dict[str, Any],
    *,
    test_data_root: str | Path = _TEST_DATA_DIR,
) -> bool:
    """True when a local staged tokenizer and dataset bundle are co-located under ``test_data_root``.

    An explicit top-level ``parameters.tokenizer`` path is used when present. Otherwise,
    ``<test_data_root>/tokenizer`` is the conventional staged tokenizer location. The tokenizer
    must be an absolute path under ``test_data_root``, not the mount root itself, and exist.
    Datasets are checked by ``_dataset_material_present_under_test_data``.
    """
    tokenizer_str = _extract_tokenizer_parameter(parameters)
    if tokenizer_str is not None and not tokenizer_str.startswith("/"):
        return False

    root = Path(test_data_root)
    try:
        root_res = root.resolve()
    except OSError:
        return False
    if not root_res.is_dir():
        return False

    tokenizer_path = (
        Path(tokenizer_str) if tokenizer_str is not None else root_res / "tokenizer"
    )
    try:
        tok_res = tokenizer_path.resolve()
    except OSError:
        return False

    if tok_res == root_res or not tok_res.is_relative_to(root_res):
        return False
    try:
        if not tok_res.exists():
            return False
    except OSError:
        return False

    return _dataset_material_present_under_test_data(root_res, tok_res)


def configure_hf_offline_environment(hf_home: str) -> None:
    """Use local Hugging Face caches only (disconnected / no huggingface.co).

    Pin Hub/datasets cache dirs under hf_home so lookups match /test_data layout after init sync.
    HF_HOME, HF_HUB_CACHE and HF_DATASETS_CACHE are set consistently so they stay aligned.
    """
    root = Path(hf_home)
    os.environ["HF_HOME"] = str(root)
    os.environ["HF_HUB_CACHE"] = str(root / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(root / "datasets")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["HF_EVALUATE_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


def _seed_hf_offline_before_lm_eval_import(settings: AdapterSettings) -> None:
    parameters = _read_job_spec_parameters(settings)
    if parameters is None:
        return
    if not _infer_auto_offline_from_local_test_data(
        parameters, test_data_root=_TEST_DATA_DIR
    ):
        return
    configure_hf_offline_environment(_TEST_DATA_DIR)


_ADAPTER_SETTINGS = _load_adapter_settings()
_seed_hf_offline_before_lm_eval_import(_ADAPTER_SETTINGS)

# NOTE: keep these imports after _seed_hf_offline_before_lm_eval_import() so HF offline env vars
# are set before lm_eval (and Hugging Face libraries) are imported.
from lm_eval import simple_evaluate  # noqa: E402
from lm_eval.tasks import TaskManager  # noqa: E402


# Eval-hub catalog IDs that differ from lm-eval task names. Tags (e.g. winogender) expand
# to multiple subtasks without a group_subtasks entry, so results are not keyed by the
# catalog id unless mapped to a single task (winogender_all = full Winogender set).
_BENCHMARK_TO_LMEVAL_TASK: dict[str, str] = {
    "winogender": "winogender_all",
    "longbenchv2": "longbench2",
}


def _resolve_lmeval_task(benchmark_id: str, task_manager: TaskManager) -> str:
    """Map eval-hub benchmark_id to the lm-eval task name used for evaluate + results."""
    if benchmark_id in _BENCHMARK_TO_LMEVAL_TASK:
        return _BENCHMARK_TO_LMEVAL_TASK[benchmark_id]
    if task_manager._name_is_tag(benchmark_id):
        raise ValueError(
            f"Benchmark {benchmark_id!r} is an lm-eval tag, not a task; "
            f"add a mapping in _BENCHMARK_TO_LMEVAL_TASK"
        )
    return benchmark_id


def _get_lmeval_task_results(results: dict[str, Any], task: str) -> dict[str, Any]:
    """Use the harness group aggregate, including its configured weighting."""
    group_results = results.get("groups", {}).get(task, {})
    if any("," in name for name in group_results):
        return group_results
    return results.get("results", {}).get(task, {})


def _get_lmeval_leaf_tasks(results: dict[str, Any], task: str) -> list[str]:
    """Resolve nested groups without counting a leaf more than once."""
    groups = results.get("group_subtasks", {})
    seen: set[str] = set()
    leaves: list[str] = []

    def visit(name: str) -> None:
        if name in seen:
            return
        seen.add(name)
        children = groups.get(name, [])
        if children:
            for child in children:
                visit(child)
        else:
            leaves.append(name)

    visit(task)
    return leaves


def _get_lmeval_sample_counts(results: dict[str, Any], task: str) -> dict[str, int]:
    counts = results.get("n-samples", {})
    if task in counts:
        return counts[task]
    leaves = _get_lmeval_leaf_tasks(results, task)
    return {
        field: sum(counts[name][field] for name in leaves)
        for field in ("original", "effective")
        if all(field in counts.get(name, {}) for name in leaves)
    }


def _get_lmeval_evaluated_count(results: dict[str, Any], task: str) -> int:
    samples = results.get("samples", {})
    leaves = _get_lmeval_leaf_tasks(results, task)
    if all(isinstance(samples.get(name), list) for name in leaves):
        return sum(len(samples[name]) for name in leaves)
    return _get_lmeval_sample_counts(results, task).get("effective", 0)


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def _jsonable(value: Any) -> Any:
    """Best-effort conversion to JSON-serializable types."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return str(value)


def _to_finite_float(metric_value: Any) -> float | None:
    """Return a finite float, or None for N/A / non-numeric / NaN / Inf.

    BBQ category bias aggregators return NaN when a category has no examples
    (common with num_examples/limit); those must not become EvaluationResults.
    """
    if metric_value == "N/A" or metric_value is None:
        return None
    try:
        value = float(metric_value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(value):
        return None
    return value


def _normalize_lmeval_metrics(task_results: dict[str, Any]) -> dict[str, float]:
    """Strip any filter suffix, prefer valid unfiltered values, skip invalid numbers."""
    candidates: dict[str, tuple[float, str]] = {}
    for name, raw_value in task_results.items():
        if "," not in name:
            continue
        metric, _, filter_name = name.rpartition(",")
        value = _to_finite_float(raw_value)
        if value is None:
            continue
        if metric not in candidates or filter_name == "none":
            candidates[metric] = (value, filter_name)
    return {name: value for name, (value, _) in candidates.items()}


def _extract_lmeval_metrics(results: dict[str, Any], task: str) -> dict[str, float]:
    """Preserve named-filter metrics and prefer the harness's weighted group result."""
    all_results = results.get("results", {})
    task_results = _get_lmeval_task_results(results, task)
    metrics = _normalize_lmeval_metrics(task_results)
    if metrics:
        return metrics
    # Preserve the adapter's existing arithmetic-mean fallback for groups.
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for subtask in results.get("group_subtasks", {}).get(task, []):
        for name, value in _normalize_lmeval_metrics(
            all_results.get(subtask, {})
        ).items():
            totals[name] = totals.get(name, 0.0) + value
            counts[name] = counts.get(name, 0) + 1
    return {name: total / counts[name] for name, total in totals.items()}


def _sanitize_error_message(msg: str) -> str:
    """Redact secrets from error text before Eval Hub callbacks."""
    s = msg

    # Authorization header / Bearer fragments (case-insensitive)
    s = re.sub(
        r"(?i)(Authorization\s*:\s*)(?:Bearer\s+)?\S+",
        r"\1[redacted]",
        s,
    )
    s = re.sub(r"(?i)\bBearer\s+[A-Za-z0-9._\-~+/]+=*", "Bearer [redacted]", s)

    # key=value secrets outside URLs (lookbehind avoids bypass via ":key=" or ",key=")
    # Longer names before "token" so access_token matches as a whole.
    s = re.sub(
        r"(?i)(?<![A-Za-z0-9_])"
        r"(access_token|auth_token|refresh_token|client_secret|private_key|secret_key|"
        r"authorization|api[_-]?key|password|token)"
        r'\s*=\s*[^\s&"\']+',
        r"\1=[redacted]",
        s,
    )

    # JSON-style "key":"value" / 'key':'value' (OAuth/error bodies)
    _json_keys = (
        r"(access_token|auth_token|refresh_token|client_secret|private_key|secret_key|"
        r"authorization|api[_-]?key|password|token)"
    )
    s = re.sub(
        rf'(?i)"{_json_keys}"\s*:\s*"((?:[^"\\]|\\.)*)"',
        r'"\1":"[redacted]"',
        s,
    )
    s = re.sub(
        rf"(?i)'{_json_keys}'\s*:\s*'((?:[^'\\]|\\.)*)'",
        r"'\1':'[redacted]'",
        s,
    )

    # URLs: strip userinfo (scheme://user:pass@host → scheme://host), fragment, query
    s = re.sub(r"(https?://)[^\s@]+@", r"\1", s)
    s = re.sub(r"(https?://[^\s#]+)#[^\s]*", r"\1", s)
    s = re.sub(r"(https?://[^\s?]+)(\?[^\s]*)", r"\1", s)

    return s


_HF_TOKEN_SECRET_HINT = (
    "Set HF_TOKEN by adding an 'hf-token' key to your "
    "model auth secret (model.auth.secret_ref)."
)


def _chained_exception_text(exc: BaseException) -> str:
    """Join ``str(exc)`` with cause/context so wrapped Hub errors stay classifiable."""
    parts: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        parts.append(str(current))
        current = current.__cause__ or current.__context__
    return "\n".join(parts)


def _is_huggingface_hub_host(hostname: str) -> bool:
    """True for huggingface.co / hf.co (and subdomains), not Inference Endpoints."""
    host = (hostname or "").lower()
    return host in {"huggingface.co", "hf.co"} or host.endswith(
        (".huggingface.co", ".hf.co")
    )


def _is_gated_huggingface_error(exc: BaseException, error_lower: str) -> bool:
    if (
        "gated repo" in error_lower
        or "gated dataset" in error_lower
        or "cannot access gated" in error_lower
    ):
        return True
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        response = getattr(current, "response", None)
        response_host = (
            urlparse(getattr(response, "url", "") or "").hostname or ""
        ).lower()
        if (
            isinstance(current, requests.HTTPError)
            and response is not None
            and response.status_code == 403
            and _is_huggingface_hub_host(response_host)
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


def _gated_hf_resource_kind(error_lower: str) -> str:
    """Return ``tokenizer``, ``dataset``, or ``resource`` for a gated Hub failure."""
    is_dataset = (
        "/datasets/" in error_lower
        or "access to dataset " in error_lower
        or "is a gated dataset" in error_lower
    )
    is_tokenizer = (
        "access to model " in error_lower
        or "/resolve/main/tokenizer" in error_lower
        or "autotokenizer" in error_lower
        or (
            "huggingface.co/" in error_lower
            and "/datasets/" not in error_lower
            and "/resolve/" in error_lower
        )
    )
    if is_tokenizer:
        return "tokenizer"
    if is_dataset:
        return "dataset"
    return "resource"


def _evaluation_failure_for_evalhub(exc: BaseException) -> tuple[str, str]:
    """Return ``(sanitized_message, message_code)`` for a failed lm_eval / adapter run."""
    error_str = str(exc)
    error_lower = _chained_exception_text(exc).lower()

    if _is_gated_huggingface_error(exc, error_lower):
        kind = _gated_hf_resource_kind(error_lower)
        if kind == "tokenizer":
            return (
                "Gated HuggingFace tokenizer error; authentication required. "
                "Specify an accessible tokenizer, or " + _HF_TOKEN_SECRET_HINT,
                "gated_tokenizer_auth_required",
            )
        if kind == "dataset":
            return (
                "Gated HuggingFace dataset error; authentication required. "
                + _HF_TOKEN_SECRET_HINT,
                "gated_dataset_auth_required",
            )
        return (
            "Gated HuggingFace resource error; authentication required. "
            + _HF_TOKEN_SECRET_HINT,
            "gated_hf_auth_required",
        )

    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        sc = exc.response.status_code
        msg = _sanitize_error_message(f"Model endpoint returned HTTP {sc}: {error_str}")
        if sc == 401:
            return msg, "model_authentication_failed"
        if sc == 403:
            return msg, "model_access_forbidden"
        if sc == 404:
            return msg, "model_endpoint_not_found"
        if sc == 408:
            return msg, "model_request_timeout"
        if sc == 429:
            return msg, "model_rate_limited"
        if 500 <= sc < 600:
            return msg, "model_server_error"

    return (
        _sanitize_error_message(f"Evaluation failed: {error_str}"),
        "evaluation_failed",
    )


def _build_additional_info(
    lmeval_results: dict,
    benchmark_id: str,
    benchmark_params: dict,
    model_args: dict,
    num_fewshot: int,
    random_seed: int,
    hf_offline: bool,
    overall_score: float | None,
    longbench_truncation_stats: dict | None = None,
) -> dict[str, Any]:
    """Build the additional_info dict from lm-eval results and run configuration.

    Collects all supplementary metadata for the EvalCard. Extracting this
    into a standalone function keeps run_benchmark_job readable and allows the
    logic to be unit-tested independently.
    """
    global_cfg = lmeval_results.get("config", {})
    task_cfg = lmeval_results.get("configs", {}).get(benchmark_id, {})
    n_samples = _get_lmeval_sample_counts(lmeval_results, benchmark_id)
    fewshot_cfg = task_cfg.get("fewshot_config") or {}

    # Primary metric — first entry in metric_list; falls back to subtask for group tasks
    metric_list = task_cfg.get("metric_list") or []
    if not metric_list:
        subtasks = lmeval_results.get("group_subtasks", {}).get(benchmark_id, [])
        if subtasks:
            first_subtask_cfg = lmeval_results.get("configs", {}).get(subtasks[0], {})
            metric_list = first_subtask_cfg.get("metric_list") or []
    primary_metric = metric_list[0].get("metric") if metric_list else None

    # CoT detection — layered heuristic (no single reliable signal in lm-eval)
    tags = task_cfg.get("tag", [])
    if isinstance(tags, str):
        tags = [tags]
    doc_to_text = str(task_cfg.get("doc_to_text", ""))
    is_cot = (
        "chain_of_thought" in tags
        or "cot" in benchmark_id.lower().replace("-", "_").split("_")
        or "think step by step" in doc_to_text.lower()
    )

    is_zero_shot = num_fewshot == 0 and not is_cot

    # alt_prompting_description: human-readable label for non-zero-shot strategies
    alt_prompting_description = None
    if not is_zero_shot:
        parts = []
        if num_fewshot > 0:
            parts.append(f"{num_fewshot}-Shot")
        if is_cot:
            parts.append("CoT")
        alt_prompting_description = " ".join(parts) if parts else None

    raw = {
        # benchmark configuration
        "num_fewshot": num_fewshot,
        "random_seed": random_seed,
        "output_type": task_cfg.get("output_type"),
        "dataset_split": task_cfg.get("test_split"),
        "primary_metric": primary_metric,
        "tags": tags if tags else None,
        "limit": global_cfg.get("limit"),
        "gen_kwargs": global_cfg.get("gen_kwargs"),
        "apply_chat_template": benchmark_params.get("apply_chat_template", False),
        # prompting strategy — score when applicable, None otherwise
        "zero_shot": overall_score if is_zero_shot else None,
        "alt_prompting": overall_score if not is_zero_shot else None,
        "alt_prompting_description": alt_prompting_description,
        "description": task_cfg.get("description") or None,
        "system_instruction": fewshot_cfg.get("system_prompt"),
        # sample counts
        "num_samples_original": n_samples.get("original"),
        "num_samples_effective": n_samples.get("effective"),
        # dataset provenance — list to support group tasks with multiple datasets
        "dataset": _build_dataset_info(lmeval_results, benchmark_id),
        "task_version": lmeval_results.get("versions", {}).get(benchmark_id),
        # runtime / reproducibility
        "lmeval_version": str(
            lmeval_results.get("lm_eval_version") or _get_lmeval_version()
        ),
        "lmeval_git_hash": lmeval_results.get("git_hash"),
        "evaluation_date": (
            datetime.fromtimestamp(lmeval_results["date"], tz=UTC).isoformat()
            if lmeval_results.get("date")
            else None
        ),
        "num_concurrent": model_args.get("num_concurrent"),
        "batch_size": model_args.get("batch_size"),
        "tokenizer": model_args.get("tokenizer"),
        "max_length": model_args.get("max_length"),
        "loglikelihood_context_overflow": model_args.get(
            "loglikelihood_context_overflow"
        ),
        "hf_offline": hf_offline,
        "timeout_seconds": int(benchmark_params.get("timeout_seconds", 300)),
    }

    is_longbench = benchmark_id == "longbench2" or benchmark_id.startswith(
        "longbench2_"
    )
    if is_longbench:
        overflow_policy = model_args.get("loglikelihood_context_overflow", "middle")
        truncation_method = {
            "middle": "middle",
            "truncate": "left",
            "error": "none",
        }[overflow_policy]
        raw.update(
            {
                "configured_context_limit_tokens": model_args.get("max_length"),
                "input_token_budget": max(
                    0, int(model_args.get("max_length", 1)) - 1
                ),
                "reserved_output_tokens": 1,
                "truncation_method": truncation_method,
                "num_examples_evaluated": n_samples.get("effective"),
                "num_examples_truncated": len(
                    (longbench_truncation_stats or {}).get(
                        "truncated_example_ids", {}
                    )
                ),
                "num_truncated_loglikelihood_requests": (
                    longbench_truncation_stats or {}
                ).get("truncated_requests", 0),
            }
        )

    # Exclude fields with None values to keep the output clean
    return {k: v for k, v in raw.items() if v is not None}


def _build_dataset_info(
    lmeval_results: dict, benchmark_id: str
) -> list[dict[str, str]] | None:
    """Build a list of dataset provenance records for the benchmark.

    For group tasks (multiple subtasks), collects dataset info from each subtask.
    Each record contains hf_repo, hf_subset, and sha read from local HF cache.
    Returns None if no dataset info can be determined.
    """
    try:
        from datasets import get_dataset_config_info
        from datasets.download.download_config import DownloadConfig
    except ImportError:
        return None

    sha_re = re.compile(r"@([0-9a-f]{40})")
    configs = lmeval_results.get("configs", {})

    # Collect task ids to inspect — the benchmark itself plus any subtasks
    subtasks = lmeval_results.get("group_subtasks", {}).get(benchmark_id, [])
    task_ids = subtasks if subtasks else [benchmark_id]

    seen = set()
    records = []
    for task_id in task_ids:
        task_cfg = configs.get(task_id, {})
        dataset_path = task_cfg.get("dataset_path")
        dataset_name = task_cfg.get("dataset_name")
        if not dataset_path:
            continue
        key = (dataset_path, dataset_name)
        if key in seen:
            continue
        seen.add(key)

        sha = None
        try:
            info = get_dataset_config_info(
                dataset_path,
                config_name=dataset_name,
                download_config=DownloadConfig(local_files_only=True),
            )
            for url in info.download_checksums or {}:
                m = sha_re.search(url)
                if m:
                    sha = m.group(1)
                    break
        except Exception:
            logger.debug(
                "_build_dataset_info: could not get SHA for %s/%s",
                dataset_path,
                dataset_name,
                exc_info=True,
            )

        record: dict[str, str] = {"hf_repo": dataset_path}
        if dataset_name:
            record["hf_subset"] = dataset_name
        if sha:
            record["sha"] = sha
        records.append(record)

    return records if records else None


def _chat_template_enabled(parameters: dict[str, Any]) -> bool:
    enabled = parameters.get("apply_chat_template", False)
    if not isinstance(enabled, bool):
        raise ValueError("parameters.apply_chat_template must be a boolean")
    return enabled


_TINYTRUTHFULQA_ANCHOR_COUNT = 100


def _tinytruthfulqa_task(task_manager: TaskManager) -> tuple[Any, dict[str, int]]:
    """Keep the standard estimate only for a complete set of anchor outcomes."""
    task = task_manager.load_task_or_group("tinyTruthfulQA")["tinyTruthfulQA"]
    aggregations = task.aggregation()
    standard_aggregation = aggregations["acc"]
    observed: dict[str, int] = {}

    def aggregate_complete_anchors(items):
        observed["num_examples_evaluated"] = len(items)
        if len(items) != _TINYTRUTHFULQA_ANCHOR_COUNT:
            return None
        return standard_aggregation(items)

    # This task instance belongs to this adapter run. Do not alter the shared
    # task YAML, library estimator or any other task's aggregation behavior.
    aggregations["acc"] = aggregate_complete_anchors
    return task, observed


def build_lmeval_config(job_spec: JobSpec) -> tuple[str, dict, str | None]:
    """Derive lm-evaluation-harness model backend + args from job spec.

    Always uses OpenAI-compatible endpoint configuration.
    Adapter-specific params (batch_size, tokenizer, parameters) come from job_spec.parameters.

    Returns:
        (model_backend, model_args, gen_kwargs)
    """
    model_spec = job_spec.model
    model_name = model_spec.name
    benchmark_params = job_spec.parameters

    # Adapter-specific settings from parameters
    _MAX_CONCURRENT = 128
    batch_size = int(benchmark_params.get("batch_size", 1))
    _raw_concurrent = int(benchmark_params.get("num_concurrent", 1))
    if _raw_concurrent <= 0:
        raise ValueError(
            f"num_concurrent must be a positive integer, got {_raw_concurrent}"
        )
    num_concurrent = min(_raw_concurrent, _MAX_CONCURRENT)
    if num_concurrent < _raw_concurrent:
        logger.warning(
            "num_concurrent clamped from %d to maximum %d",
            _raw_concurrent,
            _MAX_CONCURRENT,
        )
    timeout_seconds = int(benchmark_params.get("timeout_seconds", 300))
    context_args: dict[str, Any] = {}
    if "max_length" in benchmark_params:
        max_length = benchmark_params["max_length"]
        if (
            isinstance(max_length, bool)
            or not isinstance(max_length, int)
            or max_length < 2
        ):
            raise ValueError(
                "parameters.max_length must be an integer greater than one"
            )
        context_args["max_length"] = max_length
    task_name = _BENCHMARK_TO_LMEVAL_TASK.get(
        job_spec.benchmark_id, job_spec.benchmark_id
    )
    is_longbench = task_name == "longbench2" or task_name.startswith("longbench2_")
    if is_longbench and "max_length" not in context_args:
        raise ValueError(
            "LongBench requires parameters.max_length set to the served model's context limit"
        )
    if is_longbench or "loglikelihood_context_overflow" in benchmark_params:
        overflow = benchmark_params.get(
            "loglikelihood_context_overflow", "middle" if is_longbench else "truncate"
        )
        if overflow not in ("error", "truncate", "middle"):
            raise ValueError(
                "parameters.loglikelihood_context_overflow must be 'error', "
                "'truncate', or 'middle'"
            )
        context_args["loglikelihood_context_overflow"] = overflow
    if is_longbench:
        context_args["longbench_truncation_stats"] = {
            "truncated_example_ids": {},
            "truncated_requests": 0,
        }

    # Optional generation parameters for generate_until tasks.
    parameters = benchmark_params.get("parameters", {})
    gen_kwargs = ",".join(f"{k}={v}" for k, v in parameters.items()) or None

    # Build completions URL from model.url
    base = str(model_spec.url or "").rstrip("/")
    if not base:
        raise ValueError(
            "Job spec.model.url is required for OpenAI-compatible endpoints"
        )

    if base.endswith("/completions"):
        completions_url = base
    elif base.endswith("/v1"):
        completions_url = f"{base}/completions"
    else:
        # best-effort: if the user gave a base URL, assume /v1/completions underneath
        completions_url = f"{base}/v1/completions"

    # For OpenAI-compatible endpoints, we need a HuggingFace tokenizer.
    # The tokenizer can be specified in parameters. In disconnected deployments, use the
    # conventional staged tokenizer only when a local dataset bundle is staged alongside it.
    configured_tokenizer = _extract_tokenizer_parameter(benchmark_params)
    if configured_tokenizer is not None:
        tokenizer = configured_tokenizer
    elif _infer_auto_offline_from_local_test_data(
        benchmark_params, test_data_root=_TEST_DATA_DIR
    ):
        tokenizer = str((Path(_TEST_DATA_DIR) / "tokenizer").resolve())
    else:
        tokenizer = model_name

    # Helpful error message if tokenizer is not a valid HF model
    if tokenizer == model_name and "/" not in tokenizer:
        logger.warning(
            f"Model name '{model_name}' may not be a valid HuggingFace tokenizer. "
            f"Specify the actual model in parameters.tokenizer "
            f"(e.g., 'google/flan-t5-small' or 'meta-llama/Llama-3.1-8B-Instruct')"
        )

    if num_concurrent <= 1:
        logger.info(
            "Concurrent requests are disabled (num_concurrent=1). "
            "Add num_concurrent to benchmark parameters to enable."
        )
    else:
        logger.info("Concurrent requests enabled: num_concurrent=%d", num_concurrent)

    # Use local-completions backend for OpenAI-compatible endpoints.
    # tokenized_requests=False ensures we send string prompts, not token IDs.
    return (
        "local-completions",
        {
            "model": model_name,
            "base_url": completions_url,
            "tokenizer_backend": "huggingface",
            "tokenizer": tokenizer,
            "tokenized_requests": False,
            "num_concurrent": num_concurrent,
            "batch_size": batch_size,
            "timeout": timeout_seconds,
            **context_args,
        },
        gen_kwargs,
    )


class LMEvalAdapter(FrameworkAdapter):
    """LM Evaluation Harness adapter for EvalHub.

    This adapter integrates the lm-evaluation-harness framework with EvalHub,
    allowing benchmarks to be executed as EvalHub jobs.
    """

    def __init__(self, settings: AdapterSettings):
        """Initialize the LMEval adapter.

        Args:
            settings: Runtime configuration resolved at startup, including the
                      job spec path from EVALHUB_JOB_SPEC_PATH or the mode default.
        """
        super().__init__(settings=settings)
        self._run_info: dict[str, Any] = {}
        self.mlflow_artifacts: list[MlflowFileArtifact] = []
        logger.info("LMEval adapter initialized")

    def generate_additional_info(self, results: JobResults) -> dict[str, Any] | None:
        """Return lm-eval-specific supplementary metadata captured during the run."""
        return self._run_info or None

    def run_benchmark_job(self, config: JobSpec, callbacks: JobCallbacks) -> JobResults:
        """Run LMEval benchmark with evalhub callbacks.

        Args:
            config: Job specification to execute
            callbacks: Callback handler for status and results

        Returns:
            JobResults: Evaluation results

        Raises:
            RuntimeError: If evaluation fails
        """
        self.mlflow_artifacts = []
        start_time = time.time()

        try:
            # Auto-detect disconnected layout (see module docstring); re-apply HF env in case
            # the import-time seed skipped (e.g. job file unreadable at process start).
            benchmark_params = (
                config.parameters if isinstance(config.parameters, dict) else {}
            )
            hf_offline = _infer_auto_offline_from_local_test_data(benchmark_params)
            if hf_offline:
                test_data_dir = _TEST_DATA_DIR
                if not os.path.isdir(test_data_dir):
                    raise RuntimeError(
                        f"Local /test_data assets detected but the test-data mount "
                        f"{test_data_dir} does not exist. Ensure test_data_ref is configured so "
                        "the init container populates the directory before the adapter starts."
                    )
                configure_hf_offline_environment(test_data_dir)
                logger.info(
                    "HF offline mode (auto-detected from staged tokenizer + dataset under /test_data): "
                    "HF_HOME=%s, downloads disabled",
                    test_data_dir,
                )

            creds = resolve_model_credentials()
            if creds.api_key:
                os.environ["OPENAI_API_KEY"] = creds.api_key

            # Set HF_TOKEN for gated dataset access (e.g. leaderboard_gpqa).
            # Priority: HF_TOKEN env var > hf-token in model auth secret.
            if not os.environ.get("HF_TOKEN"):
                hf_token = read_model_auth_key("hf-token")
                if hf_token:
                    os.environ["HF_TOKEN"] = hf_token
                    logger.info("HF_TOKEN set from model auth secret (hf-token)")

            job_id = config.id
            benchmark_id = config.benchmark_id
            model_name = config.model.name

            # Number of examples from top-level JobSpec field
            # (extracted from parameters by the service)
            num_examples = config.num_examples

            # Adapter-specific params from parameters
            num_fewshot = int(benchmark_params.get("num_few_shot", 0))
            random_seed = int(benchmark_params.get("random_seed", 42))
            apply_chat_template = _chat_template_enabled(benchmark_params)

            model_backend, model_args, gen_kwargs = build_lmeval_config(config)

            # Phase 1: Initialization
            callbacks.report_status(
                JobStatusUpdate(
                    status=JobStatus.RUNNING,
                    phase=JobPhase.INITIALIZING,
                )
            )

            logger.info(f"Job ID: {job_id}")
            logger.info(f"Model: {model_name}")
            logger.info(f"Benchmark: {benchmark_id}")
            logger.info(f"Examples limit: {num_examples}")
            logger.info(f"Few-shot: {num_fewshot}")
            logger.info("Apply chat template: %s", apply_chat_template)
            logger.info("Device: cpu (forced)")
            logger.info(f"Model backend: {model_backend}")

            # Phase 2: Loading data
            callbacks.report_status(
                JobStatusUpdate(
                    status=JobStatus.RUNNING,
                    phase=JobPhase.LOADING_DATA,
                )
            )

            # Initialize task manager
            task_manager = TaskManager()
            lmeval_task = _resolve_lmeval_task(benchmark_id, task_manager)
            if lmeval_task != benchmark_id:
                logger.info(
                    "Resolved benchmark %s to lm-eval task %s",
                    benchmark_id,
                    lmeval_task,
                )

            evaluation_tasks = [lmeval_task]
            anchor_counts: dict[str, int] = {}
            if lmeval_task == "tinyTruthfulQA":
                task, anchor_counts = _tinytruthfulqa_task(task_manager)
                evaluation_tasks = [task]

            # Phase 3: Running evaluation
            callbacks.report_status(
                JobStatusUpdate(
                    status=JobStatus.RUNNING,
                    phase=JobPhase.RUNNING_EVALUATION,
                )
            )

            # Some datasets use custom HF loading scripts and require trust_remote_code.
            import datasets as _datasets

            _prev_trust_remote_code = _datasets.config.HF_DATASETS_TRUST_REMOTE_CODE
            if _needs_trust_remote_code(benchmark_id):
                _datasets.config.HF_DATASETS_TRUST_REMOTE_CODE = True
                logger.info("trust_remote_code enabled for benchmark %s", benchmark_id)

            # Run evaluation based on job spec
            # Note: batch_size is passed in model_args for local-completions backend
            try:
                with _code_eval_environment(benchmark_id):
                    if _needs_code_execution(benchmark_id):
                        logger.warning(
                            "code execution enabled for allow-listed benchmark %s",
                            benchmark_id,
                        )
                    results = simple_evaluate(
                        model=model_backend,
                        model_args=model_args,
                        tasks=evaluation_tasks,
                        num_fewshot=int(num_fewshot),
                        apply_chat_template=apply_chat_template,
                        device="cpu",
                        limit=num_examples,
                        random_seed=random_seed,
                        numpy_random_seed=random_seed,
                        torch_random_seed=random_seed,
                        task_manager=task_manager,
                        log_samples=True,
                        gen_kwargs=gen_kwargs,
                    )
            finally:
                _datasets.config.HF_DATASETS_TRUST_REMOTE_CODE = _prev_trust_remote_code
            longbench_truncation_stats = model_args.pop(
                "longbench_truncation_stats", None
            )
            # Phase 4: Post-processing
            callbacks.report_status(
                JobStatusUpdate(
                    status=JobStatus.RUNNING,
                    phase=JobPhase.POST_PROCESSING,
                )
            )

            skipped_aggregation = False
            if lmeval_task == "tinyTruthfulQA":
                actual_count = anchor_counts.get("num_examples_evaluated", 0)
                if actual_count < 1:
                    raise RuntimeError(
                        "tinyTruthfulQA produced no completed sample outcomes"
                    )
                skipped_aggregation = actual_count != _TINYTRUTHFULQA_ANCHOR_COUNT

            # Preserve stable's named-filter and group-metric handling. Missing
            # official scores from an incomplete estimate are not zero scores.
            metrics = (
                {}
                if skipped_aggregation
                else _extract_lmeval_metrics(results, lmeval_task)
            )
            evaluation_results = [
                EvaluationResult(metric_name=name, metric_value=value)
                for name, value in metrics.items()
            ]
            overall_score = next(iter(metrics.values()), None)

            # Capture run metadata for generate_additional_info() — needs overall_score
            self._run_info = _build_additional_info(
                lmeval_results=results,
                benchmark_id=lmeval_task,
                benchmark_params=benchmark_params,
                model_args=model_args,
                num_fewshot=num_fewshot,
                random_seed=random_seed,
                hf_offline=hf_offline,
                overall_score=overall_score,
                longbench_truncation_stats=longbench_truncation_stats,
            )

            # Get number of examples evaluated
            num_examples_evaluated = _get_lmeval_evaluated_count(results, lmeval_task)
            if skipped_aggregation:
                num_examples_evaluated = anchor_counts["num_examples_evaluated"]
                self._run_info.update(
                    {
                        "num_examples_evaluated": num_examples_evaluated,
                        "aggregation": {
                            "status": "skipped",
                            "required_examples": _TINYTRUTHFULQA_ANCHOR_COUNT,
                            "reason": (
                                "The standard tinyTruthfulQA gpirt estimate requires "
                                "exactly 100 predefined anchor outcomes in order. "
                                "Sample execution completed; no official score "
                                "was calculated."
                            ),
                        },
                    }
                )
                logger.info(
                    "tinyTruthfulQA completed %d sample outcomes; standard "
                    "aggregation skipped (requires %d anchor outcomes)",
                    num_examples_evaluated,
                    _TINYTRUTHFULQA_ANCHOR_COUNT,
                )

            duration = time.time() - start_time

            # Prepare metadata (convert non-serializable objects to strings)
            lmeval_config = results.get("config", {})
            serializable_config = _jsonable(lmeval_config)

            # All lm-eval metrics are numeric floats (cast above); declare accordingly.
            metrics_schema = [
                MetricSchema(name=r.metric_name, type=ResultType.NUMERIC)
                for r in evaluation_results
            ]

            # Create job results
            job_results = JobResults(
                id=job_id,
                benchmark_id=benchmark_id,
                benchmark_index=config.benchmark_index,
                model_name=model_name,
                results=evaluation_results,
                metrics_schema=metrics_schema,
                overall_score=overall_score,
                additional_info=self._run_info if skipped_aggregation else None,
                num_examples_evaluated=int(num_examples_evaluated)
                if num_examples_evaluated is not None
                else 0,
                duration_seconds=duration,
                completed_at=datetime.now(UTC),
                evaluation_metadata={
                    "lmeval_version": results.get("lm_eval_version", "unknown"),
                    "framework": "lm-evaluation-harness",
                    "config": serializable_config,
                    "job_spec": _jsonable(config.model_dump()),
                },
            )

            # Phase 5: Persist artifacts
            callbacks.report_status(
                JobStatusUpdate(
                    status=JobStatus.RUNNING,
                    phase=JobPhase.PERSISTING_ARTIFACTS,
                )
            )

            # Save results to file
            if self.local_jobs_base_path is not None:
                output_dir = self.local_jobs_base_path / "output"
            else:
                output_dir = Path(__file__).parent / "output"
            output_dir.mkdir(parents=True, exist_ok=True)

            results_file = output_dir / f"results_{job_id}.json"
            with open(results_file, "w") as f:
                json.dump(
                    job_results.model_dump(mode="json"),
                    f,
                    indent=2,
                    default=str,
                )

            # Keep output files available until the synchronous MLflow save returns.
            # The SDK streams these files without loading them into memory.
            self.mlflow_artifacts = [
                MlflowFileArtifact(
                    path=file.relative_to(output_dir).as_posix(),
                    local_path=file,
                    content_type=mimetypes.guess_type(file.name)[0]
                    or "application/octet-stream",
                )
                for file in sorted(output_dir.rglob("*"))
                if not file.is_symlink() and file.is_file()
            ]

            # Create OCI artifact (only when exports are configured)
            oci_exports = config.exports.oci if config.exports else None
            if oci_exports is not None:
                coords = oci_exports.coordinates.model_copy(deep=True)
                coords.annotations.update(
                    {
                        "org.opencontainers.image.created": datetime.now(
                            UTC
                        ).isoformat(),
                        "io.github.eval-hub.benchmark": benchmark_id,
                        "io.github.eval-hub.model": model_name,
                        "io.github.eval-hub.job_id": job_id,
                    }
                )
                oci_spec = OCIArtifactSpec(
                    files_path=output_dir,
                    coordinates=coords,
                )
                oci_result = callbacks.create_oci_artifact(oci_spec)
                job_results.oci_artifact = oci_result
                logger.info(f"OCI artifact created: {oci_result.reference}")
            else:
                logger.info("No OCI exports configured; skipping artifact persistence")

            # Return results (will be reported by entrypoint)
            return job_results

        except Exception as e:
            logger.error("Evaluation failed", exc_info=True)

            error_message, error_code = _evaluation_failure_for_evalhub(e)

            # Report failure (error_message is sanitized for external callbacks)
            callbacks.report_status(
                JobStatusUpdate(
                    status=JobStatus.FAILED,
                    error_message=MessageInfo(
                        message=error_message,
                        message_code=error_code,
                    ),
                    # Non-sensitive metadata only; revisit if exposed verbatim to end users.
                    error_details={"exception_type": type(e).__name__},
                )
            )

            raise RuntimeError(error_message) from e


def _save_mlflow_best_effort(
    callbacks: DefaultCallbacks,
    results: JobResults,
    job_spec: JobSpec,
    artifacts: list[MlflowFileArtifact],
) -> str | None:
    """Export to MLflow without failing a completed evaluation."""
    mlflow = callbacks.mlflow
    # The SDK reports FAILED before raising when an MLflow export fails.
    # Detach only its status callback during the synchronous save;
    # remove this private-attribute workaround when the SDK supports best effort.
    original_callbacks = mlflow._callbacks
    try:
        mlflow._callbacks = None
        return mlflow.save(results, job_spec, artifacts=artifacts)
    except Exception as exc:
        logger.warning(
            "MLflow export failed; continuing with evaluation results: %s",
            _sanitize_error_message(str(exc)),
        )
        return None
    finally:
        mlflow._callbacks = original_callbacks


def main() -> int:
    """Main entry point.

    The adapter uses settings resolved at startup to load:
    - Configuration from environment variables (REGISTRY_URL, etc.)
    - JobSpec from EVALHUB_JOB_SPEC_PATH, defaulting to /meta/job.json in Kubernetes

    Returns:
        int: Exit code (0 for success, 1 for failure)
    """
    try:
        # Create adapter with the settings shared by early job reads and the SDK.
        adapter = LMEvalAdapter(settings=_ADAPTER_SETTINGS)

        logger.info("=" * 80)
        logger.info("LMEval EvalHub Adapter")
        logger.info("=" * 80)
        logger.info("Loaded job spec from: %s", adapter.settings.resolved_job_spec_path)
        logger.info("Job spec configuration:")
        logger.info(f"  Job ID: {adapter.job_spec.id}")
        logger.info(f"  Benchmark: {adapter.job_spec.benchmark_id}")
        logger.info(f"  Model: {adapter.job_spec.model.name}")
        logger.info(f"  Examples: {adapter.job_spec.num_examples}")
        few_shot = adapter.job_spec.parameters.get("num_few_shot")
        logger.info(f"  Few-shot: {few_shot}")
        logger.info("=" * 80)
        logger.info(f"Callback URL: {adapter.job_spec.callback_url}")
        logger.info(f"Provider ID: {adapter.job_spec.provider_id}")
        logger.info(
            "OCI registry auth config present: %s",
            bool(adapter.settings.oci_auth_config_path),
        )
        logger.info("OCI insecure: %s", adapter.settings.oci_insecure)
        logger.info("EvalHub insecure: %s", adapter.settings.evalhub_insecure)
        logger.info("=" * 80)

        # Initialize callbacks using job spec callback_url and adapter settings
        callbacks = DefaultCallbacks.from_adapter(adapter)

        # Run evaluation
        results = adapter.run_benchmark_job(adapter.job_spec, callbacks)

        logger.info("=" * 80)
        logger.info("Evaluation completed successfully")
        logger.info(f"Overall score: {results.overall_score}")
        logger.info(f"Examples evaluated: {results.num_examples_evaluated}")
        logger.info(f"Duration: {results.duration_seconds:.2f}s")
        logger.info("=" * 80)

        # MLflow first; run id from save() is sent on report_results when SDK returns it.
        mlflow_run_id = _save_mlflow_best_effort(
            callbacks, results, adapter.job_spec, adapter.mlflow_artifacts
        )
        if mlflow_run_id:
            results.mlflow_run_id = mlflow_run_id

        # Report final results to EvalHub (status/results API)
        callbacks.report_results(results)

        return 0

    except Exception as e:
        logger.error(
            "Fatal error: %s",
            _sanitize_error_message(str(e)),
            exc_info=True,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
