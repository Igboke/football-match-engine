"""Architecture guards for the dependency rule (decision D-002).

- ``domain`` may import only the standard library and ``match_engine.domain``.
- ``application`` may import only the standard library, ``match_engine.domain``
  and ``match_engine.application``.
- Only ``composition.py`` (and adapters themselves) may import
  ``match_engine.adapters``.
"""

import ast
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "match_engine"
STDLIB = frozenset(sys.stdlib_module_names) | {"__future__"}
# Standard-library modules that do I/O or process work and therefore do not
# belong in the pure layers, even though Python ships them.
FORBIDDEN_STDLIB = frozenset(
    {
        "asyncio",
        "ctypes",
        "ftplib",
        "glob",
        "http",
        "logging",
        "multiprocessing",
        "os",
        "pathlib",
        "shutil",
        "smtplib",
        "socket",
        "sqlite3",
        "ssl",
        "subprocess",
        "tempfile",
        "urllib",
        "webbrowser",
    }
)
ALLOWED_INTERNAL: dict[str, tuple[str, ...]] = {
    "domain": ("match_engine.domain",),
    "application": ("match_engine.domain", "match_engine.application"),
}


def imported_modules(source: str) -> list[str]:
    """Return every module imported by a Python source string (absolute imports only)."""
    tree = ast.parse(source)
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules.append(node.module)
    return modules


def source_violations(source: str, layer: str) -> set[str]:
    """Return the imports in ``source`` that ``layer`` is not allowed to make."""
    allowed = ALLOWED_INTERNAL[layer]
    violations: set[str] = set()
    for module in imported_modules(source):
        root = module.split(".")[0]
        if root in STDLIB and root not in FORBIDDEN_STDLIB:
            continue
        if any(module == prefix or module.startswith(prefix + ".") for prefix in allowed):
            continue
        violations.add(module)
    return violations


def layer_violations(layer: str) -> list[str]:
    """Scan every module in ``layer`` and report forbidden imports."""
    violations: list[str] = []
    for path in sorted((SRC_ROOT / layer).rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        for module in sorted(source_violations(source, layer)):
            violations.append(f"{path.relative_to(SRC_ROOT)} imports {module}")
    return violations


def test_domain_imports_only_stdlib_and_domain() -> None:
    assert layer_violations("domain") == []


def test_application_imports_only_stdlib_domain_and_application() -> None:
    assert layer_violations("application") == []


def test_guard_flags_forbidden_imports() -> None:
    bad = (
        "import pandas as pd\n"
        "from match_engine.adapters.persistence import sqlite\n"
        "import sqlite3\n"
        "from pathlib import Path\n"
    )
    expected = {"pandas", "match_engine.adapters.persistence", "sqlite3", "pathlib"}
    assert source_violations(bad, "domain") == expected
    assert source_violations(bad, "application") == expected

    good = (
        "from __future__ import annotations\n"
        "import math\n"
        "from match_engine.domain.elo import EloEngine\n"
    )
    assert source_violations(good, "domain") == set()
    assert source_violations(good, "application") == set()


def test_only_composition_and_adapters_import_adapters() -> None:
    offenders: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        relative = path.relative_to(SRC_ROOT).as_posix()
        if relative.startswith("adapters/") or relative == "composition.py":
            continue
        for module in imported_modules(path.read_text(encoding="utf-8")):
            if module == "match_engine.adapters" or module.startswith("match_engine.adapters."):
                offenders.append(f"{relative} imports {module}")
    assert offenders == []
