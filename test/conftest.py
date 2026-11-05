"""Fast and slow tests.

    pytest                       every test
    pytest -n auto               every test, spread over the CPU cores (pytest-xdist)
    pytest --fast                only the fast tests (well under a minute)
    pytest --update-slow         also add to slow_tests.txt every test that took
                                 SLOW_SECONDS or more (works with --fast too)

A slow test is one listed in ``slow_tests.txt``: most build a full organ.
``--fast`` is for quick checks while working; run the whole suite before a commit.
"""

import os
from collections import defaultdict

import pytest

SLOW_LIST = os.path.join(os.path.dirname(__file__), "slow_tests.txt")
SLOW_SECONDS = 1.0


def _key(item_or_nodeid) -> str:
    """``file.py::test_name[param]``, independent of where pytest was started."""
    nodeid = getattr(item_or_nodeid, "nodeid", item_or_nodeid)
    path, _, name = nodeid.partition("::")
    return f"{os.path.basename(path)}::{name}"


def _slow_keys() -> set:
    if not os.path.exists(SLOW_LIST):
        return set()
    with open(SLOW_LIST) as f:
        return {line.strip() for line in f if line.strip() and not line.startswith("#")}


def pytest_addoption(parser):
    parser.addoption("--fast", action="store_true",
                     help="skip the slow tests listed in slow_tests.txt")
    parser.addoption("--update-slow", action="store_true",
                     help=f"add to slow_tests.txt the tests that took {SLOW_SECONDS} s or more")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: a test listed in slow_tests.txt")


def pytest_collection_modifyitems(config, items):
    slow = _slow_keys()
    keep, dropped = [], []
    for item in items:
        if _key(item) in slow:
            item.add_marker(pytest.mark.slow)
            if config.getoption("--fast"):
                dropped.append(item)
                continue
        keep.append(item)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = keep


_DURATIONS = defaultdict(float)     # test key -> run time (s), its setup excluded


def pytest_runtest_logreport(report):
    # Called in the main process with pytest-xdist too, so the times are complete.
    # The setup is left out: a fixture shared by a module is paid by whichever of
    # its tests runs first, so counting it would move that cost from test to test.
    if report.when == "call":
        _DURATIONS[_key(report.nodeid)] += report.duration


def pytest_sessionfinish(session, exitstatus):
    config = session.config
    if not config.getoption("--update-slow") or hasattr(config, "workerinput"):
        return                                  # only once, in the main process
    # Only adds: a test can be fast in the full run because an earlier (slow)
    # test built and cached the organ it uses, and slow once that test is left
    # out.  So time it in both runs; to rebuild the list, delete the file and run
    # `pytest --update-slow`, then `pytest --fast --update-slow` until it is stable.
    known = _slow_keys()
    new = sorted(k for k, t in _DURATIONS.items() if t >= SLOW_SECONDS and k not in known)
    with open(SLOW_LIST, "w") as f:
        f.write(f"# Tests taking {SLOW_SECONDS} s or more to run, kept up to date by\n"
                "# `pytest --update-slow` (see conftest.py). `pytest --fast` skips them.\n")
        for k in sorted(known | set(new)):
            f.write(f"{k}\n")
    print(f"\nslow_tests.txt: {len(new)} test(s) added, {len(known) + len(new)} slow in all")
