"""Shared test configuration: isolate the httk configuration of every test."""

import os
from pathlib import Path

import pytest

#: The ``tests/`` directory and the repository root, for tests that read repository files.
TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent

# Keep each BLAS runtime of the many short-lived runner processes to one thread;
# child runners inherit this.
for _thread_limit in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread_limit] = "1"


@pytest.fixture(autouse=True)
def _isolated_httk_config(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every test its own httk config and data home, so no workspace registry leaks between tests."""

    monkeypatch.setenv("HTTK_CONFIG_HOME", str(tmp_path_factory.mktemp("httk-config")))
    monkeypatch.setenv("HTTK_DATA_HOME", str(tmp_path_factory.mktemp("httk-store")))
    # A developer's launch prefix must not leak into the tests.
    monkeypatch.delenv("HTTK_WORKFLOW_LAUNCH", raising=False)
    # Nor an attempt context or VASP setting, which the launch wrapper reads.
    for variable in (
        "HTTK_WORKFLOW_CONTEXT",
        "HTTK_WORKFLOW_JOB_DIR",
        "HTTK_WORKFLOW_STOP_WARNING",
        "HTTK_WORKFLOW_DEADLINE",
        "HTTK_VASP_PARALLELIZATION",
        "HTTK_VASP_NBANDS_ROUNDING",
        "HTTK_VASP_NCL_COMMAND",
        "HTTK_VASP_GAMMA_COMMAND",
    ):
        monkeypatch.delenv(variable, raising=False)


def time_limit(seconds: float, ceiling: float | None = None) -> float:
    """Return the wall-clock limit for work expected to take well under *seconds*.

    Local runs keep the limit as written, so a slowdown shows first where it is cheapest to
    investigate. Remote CI (``CI`` set, as GitHub Actions does) shares a few CPUs between many
    test workers, so it multiplies the limit by 10; ``HTTK_TEST_TIME_SCALE`` overrides the factor.
    *ceiling* caps the scaled limit below the slow path the test rules out when that path is a
    fixed time, such as a timeout in the code, so a scaled limit never accepts it.
    """
    raw = os.environ.get("HTTK_TEST_TIME_SCALE", "").strip()
    if raw:
        scale = float(raw)
        if not 0 < scale < float("inf"):
            raise ValueError(f"HTTK_TEST_TIME_SCALE must be a positive number, not {raw!r}")
    else:
        scale = 1.0 if os.environ.get("CI", "").strip().lower() in ("", "0", "false") else 10.0
    scaled = seconds * scale
    return scaled if ceiling is None else min(scaled, ceiling)
