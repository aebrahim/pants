# Copyright 2026 Pants project contributors (see CONTRIBUTORS.md).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""A persistent, cross-process cache of `@rule` awaitable scans.

Every `@rule` (and rule helper) is decorated at import time, and decoration statically analyzes the
function's source (see `rule_visitor.collect_awaitables`) to find the rules it calls. That analysis
`ast.parse`s every rule module, and costs on the order of a second of single-threaded CPU on every
Pants startup without pantsd -- e.g. on every ephemeral CI worker.

The results only depend on Pants' own source code, so we persist them, keyed by a fingerprint of
the installed Pants distribution (and Python version), and skip the analysis on later runs.

Soundness: an entry for a function may reflect names resolved through any module that the
function's module imports. We therefore only persist entries for module-level functions defined
in the `pants` package (which can't capture plugin values via closures), and invalidate the entire
cache whenever any file in the `pants` package changes. Entries for plugin code are always computed
afresh. A cache miss (or any error reading the cache) falls back to the normal analysis.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pants.engine.internals.selectors import AwaitableConstraints

logger = logging.getLogger(__name__)

# Set to "0"/"false" to disable. This is read from the environment rather than from an option
# because rules are decorated while modules are imported, before options are parsed.
ENV_VAR = "PANTS_RULE_SCAN_CACHE"

# Bump when the format or the semantics of the analysis changes.
_FORMAT_VERSION = 1

_NATIVE_ENGINE_MODULE = "pants.engine.internals.native_engine"

# How many fingerprints' caches to keep (e.g. when switching between Pants versions).
_MAX_CACHE_FILES = 4

_TypeRef = tuple[str, str]  # (module, qualname)
_EntryJson = list[Any]


def _pants_package_dir() -> Path:
    import pants.engine

    return Path(pants.engine.__file__).parent.parent


def _fingerprint_pants_package(pkg_dir: Path) -> str:
    """A fingerprint which changes whenever any source file in the `pants` package changes."""
    h = hashlib.sha256()
    h.update(f"v{_FORMAT_VERSION}:{sys.version}:{sys.implementation.cache_tag}".encode())

    # An installed wheel lists the content hash of every file it installed in its `RECORD`.
    records = sorted(pkg_dir.parent.glob("pantsbuild_pants-*.dist-info/RECORD"))
    if len(records) == 1:
        h.update(b"record:")
        h.update(records[0].read_bytes())
        return h.hexdigest()

    # Otherwise (e.g. running from a source checkout), fall back to file metadata.
    h.update(b"stat:")
    for dirpath, dirnames, filenames in os.walk(pkg_dir):
        dirnames.sort()
        for name in sorted(filenames):
            if name.endswith(".py"):
                path = os.path.join(dirpath, name)
                st = os.stat(path)
                h.update(f"{path}:{st.st_size}:{st.st_mtime_ns}\n".encode())
    return h.hexdigest()


def _type_ref(typ: Any) -> _TypeRef | None:
    """Return a reference to `typ` that `_resolve_type` will resolve back to it, if possible."""
    module = getattr(typ, "__module__", None)
    qualname = getattr(typ, "__qualname__", None)
    if not isinstance(module, str) or not isinstance(qualname, str):
        return None
    # Types defined by the native engine report their `__module__` as `builtins`.
    for candidate in (module, _NATIVE_ENGINE_MODULE):
        if _resolve_type((candidate, qualname)) is typ:
            return (candidate, qualname)
    return None


def _resolve_type(ref: _TypeRef) -> Any:
    module_name, qualname = ref
    if "<locals>" in qualname:
        return None
    obj: Any = sys.modules.get(module_name)
    for attr in qualname.split("."):
        if obj is None:
            return None
        obj = getattr(obj, attr, None)
    return obj if isinstance(obj, type) else None


def _encode(awaitables: list[AwaitableConstraints]) -> _EntryJson | None:
    encoded = []
    for a in awaitables:
        output_type = _type_ref(a.output_type)
        input_types = [_type_ref(t) for t in a.input_types]
        if output_type is None or any(t is None for t in input_types):
            return None
        encoded.append([a.rule_id, output_type, a.explicit_args_arity, input_types])
    return encoded


def _decode(entry: _EntryJson) -> list[AwaitableConstraints] | None:
    decoded = []
    for rule_id, output_ref, arity, input_refs in entry:
        output_type = _resolve_type((output_ref[0], output_ref[1]))
        input_types = tuple(_resolve_type((ref[0], ref[1])) for ref in input_refs)
        if output_type is None or any(t is None for t in input_types):
            # Not (yet) importable in this process: fall back to the analysis.
            return None
        decoded.append(AwaitableConstraints(rule_id, output_type, arity, input_types))
    return decoded


class RuleScanCache:
    def __init__(self, cache_dir: Path, pkg_dir: Path) -> None:
        self._lock = threading.Lock()
        self._cache_dir = cache_dir
        self._pkg_dir = pkg_dir
        # Whether each module is eligible: computed once per module rather than per function.
        self._eligible_modules: dict[str, bool] = {}
        self._path: Path | None = None
        self._entries: dict[str, _EntryJson] | None = None
        self._dirty = False
        self.hits = 0
        self.misses = 0

    def _load(self) -> dict[str, _EntryJson]:
        # NB: Called with the lock held.
        if self._entries is None:
            self._path = self._cache_dir / f"{_fingerprint_pants_package(self._pkg_dir)}.json"
            self._entries = self._read(self._path)
        return self._entries

    @staticmethod
    def _read(path: Path) -> dict[str, _EntryJson]:
        try:
            with path.open("rb") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except FileNotFoundError:
            return {}
        except Exception as e:
            logger.debug(f"Ignoring unreadable rule scan cache {path}: {e}")
            return {}

    def _key(self, func: Callable) -> str | None:
        """Only module-level, closure-free functions in the `pants` package are eligible."""
        code = getattr(func, "__code__", None)
        qualname = getattr(func, "__qualname__", "")
        module_name = getattr(func, "__module__", None)
        if code is None or code.co_freevars or "<locals>" in qualname or not module_name:
            return None
        eligible = self._eligible_modules.get(module_name)
        if eligible is None:
            eligible = self._eligible_modules[module_name] = self._is_eligible_module(module_name)
        if not eligible:
            return None
        return f"{module_name}:{qualname}:{code.co_firstlineno}"

    def _is_eligible_module(self, module_name: str) -> bool:
        if module_name != "pants" and not module_name.startswith("pants."):
            return False
        module_file = getattr(sys.modules.get(module_name), "__file__", None)
        # NB: Excludes e.g. a plugin distribution which uses the `pants.` namespace.
        return isinstance(module_file, str) and Path(module_file).is_relative_to(self._pkg_dir)

    def get_or_compute(
        self, func: Callable, compute: Callable[[], list[AwaitableConstraints]]
    ) -> list[AwaitableConstraints]:
        key = self._key(func)
        if key is None:
            return compute()

        with self._lock:
            entry = self._load().get(key)
        if entry is not None:
            decoded = _decode(entry)
            if decoded is not None:
                self.hits += 1
                return decoded

        self.misses += 1
        awaitables = compute()
        encoded = _encode(awaitables)
        if encoded is not None:
            with self._lock:
                self._load()[key] = encoded
                self._dirty = True
        return awaitables

    def flush(self) -> None:
        """Persist new entries, merging with any written concurrently by other processes."""
        logger.debug(f"Rule scan cache: {self.hits} hits, {self.misses} misses.")
        with self._lock:
            if not self._dirty or self._path is None or self._entries is None:
                return
            try:
                self._cache_dir.mkdir(parents=True, exist_ok=True)
                merged = {**self._read(self._path), **self._entries}
                tmp = self._path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
                tmp.write_text(json.dumps(merged, separators=(",", ":")))
                os.replace(tmp, self._path)
                self._entries = merged
                self._dirty = False
                self._prune()
            except OSError as e:
                logger.debug(f"Failed to write rule scan cache {self._path}: {e}")

    def _prune(self) -> None:
        """Remove caches for all but the most recently written few fingerprints.

        A new fingerprint is created for every Pants version (or source change), so without pruning
        stale caches would accumulate.
        """
        # NB: Called with the lock held.
        try:
            caches = sorted(
                self._cache_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True
            )
            for stale in caches[_MAX_CACHE_FILES:]:
                stale.unlink(missing_ok=True)
        except OSError as e:
            logger.debug(f"Failed to prune rule scan caches in {self._cache_dir}: {e}")


def _create() -> RuleScanCache | None:
    if os.environ.get(ENV_VAR, "").lower() in ("0", "false", "no", "off"):
        return None
    try:
        from pants.engine.internals.native_engine import default_cache_path

        cache_dir = Path(default_cache_path()) / "rule_scan"
        return RuleScanCache(cache_dir, _pants_package_dir())
    except Exception as e:
        logger.debug(f"Rule scan cache disabled: {e}")
        return None


RULE_SCAN_CACHE: RuleScanCache | None = _create()
