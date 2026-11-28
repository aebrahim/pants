# Copyright 2026 Pants project contributors (see CONTRIBUTORS.md).
# Licensed under the Apache License, Version 2.0 (see LICENSE).

from __future__ import annotations

import os
from pathlib import Path

import pytest

from pants.engine.internals.rule_scan_cache import (
    _MAX_CACHE_FILES,
    RuleScanCache,
    _fingerprint_pants_package,
    _pants_package_dir,
    _resolve_type,
    _type_ref,
)
from pants.engine.internals.rule_visitor import _AwaitableCollector
from pants.engine.internals.selectors import AwaitableConstraints
from pants.engine.rules import implicitly, rule


class Input:
    pass


class Output:
    pass


@rule
async def output_from_input(i: Input) -> Output:
    return Output()


@rule
async def str_from_int(i: int) -> str:
    return str(i)


async def module_level_helper(i: Input) -> str:
    await output_from_input(i)
    return await str_from_int(**implicitly({1: int}))


# The undecorated function behind the `@rule`, as `rules.py` passes it to `collect_awaitables`.
_output_from_input_impl = output_from_input.__wrapped__  # type: ignore[attr-defined]


def _new_cache(tmp_path: Path) -> RuleScanCache:
    return RuleScanCache(tmp_path / "rule_scan", _pants_package_dir())


def _scan(func) -> list[AwaitableConstraints]:
    return _AwaitableCollector(func).awaitables


class Counter:
    def __init__(self, func) -> None:
        self.func = func
        self.calls = 0

    def __call__(self) -> list[AwaitableConstraints]:
        self.calls += 1
        return _scan(self.func)


def test_round_trip_across_processes(tmp_path: Path) -> None:
    expected = _scan(module_level_helper)
    assert len(expected) == 2

    first = _new_cache(tmp_path)
    compute = Counter(module_level_helper)
    assert first.get_or_compute(module_level_helper, compute) == expected
    assert compute.calls == 1
    first.flush()

    # A fresh instance (as in a new process) reads the entry back without re-scanning.
    second = _new_cache(tmp_path)
    compute = Counter(module_level_helper)
    assert second.get_or_compute(module_level_helper, compute) == expected
    assert compute.calls == 0
    assert (second.hits, second.misses) == (1, 0)


def test_closures_and_local_functions_are_not_cached(tmp_path: Path) -> None:
    def make_helper(t: type):
        async def local_helper(i: Input) -> Output:
            assert t
            return await output_from_input(i)

        return local_helper

    helper = make_helper(Input)
    for _ in range(2):
        cache = _new_cache(tmp_path)
        compute = Counter(helper)
        cache.get_or_compute(helper, compute)
        cache.flush()
        assert compute.calls == 1
    assert not list((tmp_path / "rule_scan").glob("*.json"))


def test_functions_outside_pants_package_are_not_cached(tmp_path: Path) -> None:
    # Pretend that the `pants` package lives elsewhere, as for a plugin in the `pants.` namespace.
    cache = RuleScanCache(tmp_path / "rule_scan", tmp_path / "elsewhere")
    compute = Counter(module_level_helper)
    cache.get_or_compute(module_level_helper, compute)
    cache.get_or_compute(module_level_helper, compute)
    assert compute.calls == 2


def test_unresolvable_entry_falls_back_to_scan(tmp_path: Path) -> None:
    cache = _new_cache(tmp_path)
    cache.get_or_compute(module_level_helper, Counter(module_level_helper))
    cache.flush()
    assert cache._path is not None
    cache._path.write_text(
        cache._path.read_text().replace(f'"{__name__}","Output"', '"no.such.module","Output"')
    )

    fresh = _new_cache(tmp_path)
    compute = Counter(module_level_helper)
    assert fresh.get_or_compute(module_level_helper, compute) == _scan(module_level_helper)
    assert compute.calls == 1


@pytest.mark.parametrize("contents", ["", "not json", "[1, 2]"])
def test_corrupt_cache_is_ignored(tmp_path: Path, contents: str) -> None:
    cache = _new_cache(tmp_path)
    cache.get_or_compute(module_level_helper, Counter(module_level_helper))
    cache.flush()
    assert cache._path is not None
    cache._path.write_text(contents)

    fresh = _new_cache(tmp_path)
    compute = Counter(module_level_helper)
    assert fresh.get_or_compute(module_level_helper, compute) == _scan(module_level_helper)
    assert compute.calls == 1
    fresh.flush()
    assert _new_cache(tmp_path).get_or_compute(module_level_helper, Counter(module_level_helper))


def test_flush_merges_concurrent_writers(tmp_path: Path) -> None:
    a = _new_cache(tmp_path)
    b = _new_cache(tmp_path)
    a.get_or_compute(module_level_helper, Counter(module_level_helper))
    b.get_or_compute(_output_from_input_impl, Counter(_output_from_input_impl))
    a.flush()
    b.flush()

    fresh = _new_cache(tmp_path)
    for func in (module_level_helper, _output_from_input_impl):
        compute = Counter(func)
        fresh.get_or_compute(func, compute)
        assert compute.calls == 0


def test_fingerprint_changes_with_source(tmp_path: Path) -> None:
    pkg = tmp_path / "pants"
    pkg.mkdir()
    (pkg / "mod.py").write_text("x = 1\n")
    before = _fingerprint_pants_package(pkg)
    assert before == _fingerprint_pants_package(pkg)
    (pkg / "mod.py").write_text("x = 22\n")
    assert before != _fingerprint_pants_package(pkg)


def test_fingerprint_prefers_wheel_record(tmp_path: Path) -> None:
    pkg = tmp_path / "pants"
    pkg.mkdir()
    (pkg / "mod.py").write_text("x = 1\n")
    dist_info = tmp_path / "pantsbuild_pants-1.0.0.dist-info"
    dist_info.mkdir()
    record = dist_info / "RECORD"
    record.write_text("pants/mod.py,sha256=aaa,6\n")
    before = _fingerprint_pants_package(pkg)
    # File metadata is ignored when there is a RECORD...
    (pkg / "mod.py").write_text("x = 22\n")
    assert before == _fingerprint_pants_package(pkg)
    # ...which changes whenever any installed file's content does.
    record.write_text("pants/mod.py,sha256=bbb,7\n")
    assert before != _fingerprint_pants_package(pkg)


def test_native_engine_types_round_trip(tmp_path: Path) -> None:
    from pants.engine.fs import Digest

    # Types defined in Rust report `builtins` as their module.
    assert Digest.__module__ == "builtins"
    assert _type_ref(Digest) == ("pants.engine.internals.native_engine", "Digest")
    assert _resolve_type(_type_ref(Digest)) is Digest  # type: ignore[arg-type]


def test_prunes_stale_fingerprints(tmp_path: Path) -> None:
    cache_dir = tmp_path / "rule_scan"
    cache_dir.mkdir()
    for i in range(_MAX_CACHE_FILES + 2):
        stale = cache_dir / f"stale{i}.json"
        stale.write_text("{}")
        os.utime(stale, (i, i))

    cache = _new_cache(tmp_path)
    cache.get_or_compute(module_level_helper, Counter(module_level_helper))
    cache.flush()
    remaining = {p.name for p in cache_dir.glob("*.json")}
    assert cache._path is not None and cache._path.name in remaining
    assert len(remaining) == _MAX_CACHE_FILES
    assert "stale0.json" not in remaining


def test_concurrent_runs_share_one_cache(tmp_path: Path) -> None:
    # As when concurrent runs load backends at once under pantsd: lookups and flushes race on one
    # process-wide cache, and every caller must observe equal results.
    from concurrent.futures import ThreadPoolExecutor

    funcs = [module_level_helper, _output_from_input_impl]
    expected = {f: _scan(f) for f in funcs}
    cache = _new_cache(tmp_path)

    def run(i: int) -> None:
        func = funcs[i % len(funcs)]
        assert cache.get_or_compute(func, Counter(func)) == expected[func]
        cache.flush()

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(run, range(64)))

    fresh = _new_cache(tmp_path)
    for func in funcs:
        compute = Counter(func)
        assert fresh.get_or_compute(func, compute) == expected[func]
        assert compute.calls == 0
