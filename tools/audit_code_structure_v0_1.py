#!/usr/bin/env python3
"""
Read-only code-structure audit for the EyeWink repository.

Outputs:
  code_audit/file_inventory.csv
  code_audit/python_dependencies.csv
  code_audit/entry_points.csv
  code_audit/version_groups.csv
  code_audit/duplicate_basenames.csv
  code_audit/documentation_references.csv
  code_audit/code_structure_audit.md

The script does not modify project source files.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import os
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

CODE_EXTENSIONS = {".py", ".ps1", ".ipynb", ".yaml", ".yml", ".json", ".md"}

DEFAULT_EXCLUDED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    "code_audit",
}

VERSION_RE = re.compile(r"^(?P<base>.+)_v(?P<version>\d+(?:_\d+)*)$")
PATH_REF_RE = re.compile(
    r"(?<![\w.-])("
    r"(?:src|tools|config|docs?|preregistration|archive|notebooks)"
    r"[\\/][\w./\\-]+\.(?:py|ps1|ipynb|ya?ml|json|md)"
    r")"
)


@dataclass(frozen=True)
class PythonFileInfo:
    path: str
    imports: tuple[str, ...]
    has_main_guard: bool
    parse_error: str


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rel_posix(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def iter_project_files(root: Path, excluded_dirs: set[str]) -> Iterable[Path]:
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(part in excluded_dirs for part in rel_parts):
            continue
        if path.suffix.lower() in CODE_EXTENSIONS:
            yield path


def read_text_best_effort(path: Path) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1251", "latin-1"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def parse_python(path: Path, root: Path) -> PythonFileInfo:
    text = read_text_best_effort(path)
    imports: set[str] = set()
    parse_error = ""
    has_main_guard = False

    try:
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                prefix = "." * node.level
                module = node.module or ""
                imports.add(prefix + module)
            elif isinstance(node, ast.If):
                test = node.test
                if (
                    isinstance(test, ast.Compare)
                    and isinstance(test.left, ast.Name)
                    and test.left.id == "__name__"
                    and len(test.ops) == 1
                    and isinstance(test.ops[0], ast.Eq)
                    and len(test.comparators) == 1
                    and isinstance(test.comparators[0], ast.Constant)
                    and test.comparators[0].value == "__main__"
                ):
                    has_main_guard = True
    except SyntaxError as exc:
        parse_error = f"{exc.msg} at line {exc.lineno}"

    return PythonFileInfo(
        path=rel_posix(path, root),
        imports=tuple(sorted(imports)),
        has_main_guard=has_main_guard,
        parse_error=parse_error,
    )


def module_candidates(root: Path, py_files: list[Path]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for path in py_files:
        rel = path.relative_to(root).with_suffix("")
        parts = list(rel.parts)

        module_full = ".".join(parts)
        mapping[module_full] = rel_posix(path, root)

        if parts and parts[0] == "src":
            mapping[".".join(parts[1:])] = rel_posix(path, root)

        mapping[path.stem] = rel_posix(path, root)
    return mapping


def resolve_local_import(
    import_name: str,
    importer_path: str,
    module_map: dict[str, str],
) -> str:
    clean = import_name.lstrip(".")
    if not clean:
        return ""

    candidates = [clean]
    parts = clean.split(".")
    while len(parts) > 1:
        parts.pop()
        candidates.append(".".join(parts))

    for candidate in candidates:
        if candidate in module_map:
            return module_map[candidate]
        stem = candidate.split(".")[-1]
        if stem in module_map:
            return module_map[stem]
    return ""


def git_output(root: Path, *args: str) -> str:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except Exception:
        return ""


def classify_path(path: str, inbound_count: int, has_main_guard: bool) -> str:
    lower = path.lower()

    if lower.startswith("archive/"):
        return "ARCHIVED"
    if "/pilot" in lower or lower.startswith("pilot_") or "pilot_" in lower:
        return "PILOT_ONLY"
    if lower.startswith("notebooks/"):
        return "NOTEBOOK"
    if lower.startswith("preregistration/"):
        return "FREEZE_DOCUMENTATION"
    if lower.startswith("tools/"):
        return "MAINTENANCE_OR_TOOL"
    if lower.startswith("config/"):
        return "CONFIGURATION"
    if lower.endswith(".py") and inbound_count > 0:
        return "ACTIVE_DEPENDENCY_CANDIDATE"
    if lower.endswith(".py") and has_main_guard:
        return "ENTRY_POINT_CANDIDATE"
    return "UNCLASSIFIED"


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit EyeWink code structure.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Repository root. Default: current directory.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("code_audit"),
        help="Output directory relative to repository root.",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    out_dir = args.out if args.out.is_absolute() else root / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    excluded_dirs = set(DEFAULT_EXCLUDED_DIRS)
    project_files = sorted(iter_project_files(root, excluded_dirs))
    py_files = [p for p in project_files if p.suffix.lower() == ".py"]

    py_info = {info.path: info for info in (parse_python(p, root) for p in py_files)}
    module_map = module_candidates(root, py_files)

    dependency_rows: list[dict[str, object]] = []
    inbound: defaultdict[str, int] = defaultdict(int)

    for importer, info in sorted(py_info.items()):
        for import_name in info.imports:
            resolved = resolve_local_import(import_name, importer, module_map)
            is_local = bool(resolved)
            if is_local:
                inbound[resolved] += 1
            dependency_rows.append(
                {
                    "importer": importer,
                    "import_name": import_name,
                    "resolved_local_path": resolved,
                    "is_local": is_local,
                }
            )

    inventory_rows: list[dict[str, object]] = []
    entry_rows: list[dict[str, object]] = []

    for path in project_files:
        rel = rel_posix(path, root)
        info = py_info.get(rel)
        has_main_guard = bool(info and info.has_main_guard)
        parse_error = info.parse_error if info else ""
        status = classify_path(rel, inbound[rel], has_main_guard)

        inventory_rows.append(
            {
                "path": rel,
                "extension": path.suffix.lower(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "has_main_guard": has_main_guard,
                "local_inbound_imports": inbound[rel],
                "status_candidate": status,
                "parse_error": parse_error,
            }
        )

        if info and info.has_main_guard:
            entry_rows.append(
                {
                    "path": rel,
                    "status_candidate": status,
                    "parse_error": info.parse_error,
                }
            )

    version_groups: defaultdict[str, list[tuple[str, str]]] = defaultdict(list)
    basename_groups: defaultdict[str, list[str]] = defaultdict(list)

    for path in project_files:
        rel = rel_posix(path, root)
        basename_groups[path.name].append(rel)

        match = VERSION_RE.match(path.stem)
        if match:
            key = f"{match.group('base')}{path.suffix.lower()}"
            version_groups[key].append((match.group("version"), rel))

    version_rows: list[dict[str, object]] = []
    for group, items in sorted(version_groups.items()):
        if len(items) < 2:
            continue
        versions = sorted(items, key=lambda item: tuple(int(x) for x in item[0].split("_")))
        for version, rel in versions:
            version_rows.append(
                {
                    "version_group": group,
                    "version": version,
                    "path": rel,
                    "latest_in_group": rel == versions[-1][1],
                }
            )

    duplicate_rows: list[dict[str, object]] = []
    for basename, paths in sorted(basename_groups.items()):
        if len(paths) < 2:
            continue
        hashes = {}
        for rel in paths:
            hashes[rel] = sha256_file(root / rel)
        unique_hashes = len(set(hashes.values()))
        for rel in sorted(paths):
            duplicate_rows.append(
                {
                    "basename": basename,
                    "path": rel,
                    "sha256": hashes[rel],
                    "identical_content_group": unique_hashes == 1,
                }
            )

    documentation_rows: list[dict[str, object]] = []
    for path in project_files:
        if path.suffix.lower() != ".md":
            continue
        rel = rel_posix(path, root)
        text = read_text_best_effort(path)
        for line_no, line in enumerate(text.splitlines(), start=1):
            for match in PATH_REF_RE.finditer(line):
                reference = match.group(1).replace("\\", "/")
                documentation_rows.append(
                    {
                        "document": rel,
                        "line": line_no,
                        "reference": reference,
                        "target_exists": (root / reference).exists(),
                    }
                )

    write_csv(
        out_dir / "file_inventory.csv",
        [
            "path",
            "extension",
            "size_bytes",
            "sha256",
            "has_main_guard",
            "local_inbound_imports",
            "status_candidate",
            "parse_error",
        ],
        inventory_rows,
    )
    write_csv(
        out_dir / "python_dependencies.csv",
        ["importer", "import_name", "resolved_local_path", "is_local"],
        dependency_rows,
    )
    write_csv(
        out_dir / "entry_points.csv",
        ["path", "status_candidate", "parse_error"],
        entry_rows,
    )
    write_csv(
        out_dir / "version_groups.csv",
        ["version_group", "version", "path", "latest_in_group"],
        version_rows,
    )
    write_csv(
        out_dir / "duplicate_basenames.csv",
        ["basename", "path", "sha256", "identical_content_group"],
        duplicate_rows,
    )
    write_csv(
        out_dir / "documentation_references.csv",
        ["document", "line", "reference", "target_exists"],
        documentation_rows,
    )

    branch = git_output(root, "branch", "--show-current")
    commit = git_output(root, "rev-parse", "HEAD")
    status = git_output(root, "status", "--short")

    unresolved_local_candidates = [
        row
        for row in dependency_rows
        if not row["is_local"]
        and str(row["import_name"]).split(".")[0]
        in {p.stem for p in py_files}
    ]
    broken_doc_refs = [row for row in documentation_rows if not row["target_exists"]]

    summary = f"""# EyeWink code-structure audit

## Repository state

- Branch: `{branch or "unknown"}`
- Commit: `{commit or "unknown"}`
- Working tree: `{"clean" if not status else "not clean"}`
- Audited files: {len(project_files)}
- Python files: {len(py_files)}
- Python entry-point candidates: {len(entry_rows)}
- Versioned-file rows: {len(version_rows)}
- Duplicate-basename rows: {len(duplicate_rows)}
- Documentation path references: {len(documentation_rows)}
- Broken documentation path references: {len(broken_doc_refs)}
- Python parse errors: {sum(bool(info.parse_error) for info in py_info.values())}

## Important interpretation note

The generated statuses are candidates only. A human reviewer must confirm whether each file is:

- ACTIVE_PRODUCTION
- ACTIVE_DEPENDENCY
- PILOT_ONLY
- FROZEN_REFERENCE
- OBSOLETE
- UNCLASSIFIED

No source file was modified by this audit.

## Generated files

- `file_inventory.csv`
- `python_dependencies.csv`
- `entry_points.csv`
- `version_groups.csv`
- `duplicate_basenames.csv`
- `documentation_references.csv`
"""
    (out_dir / "code_structure_audit.md").write_text(summary, encoding="utf-8")

    print(f"Audit complete: {out_dir}")
    print(f"Files audited: {len(project_files)}")
    print(f"Python files: {len(py_files)}")
    print(f"Entry-point candidates: {len(entry_rows)}")
    print(f"Broken documentation references: {len(broken_doc_refs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
