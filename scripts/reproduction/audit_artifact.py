#!/usr/bin/env python3
"""Audit public repository hygiene: no private paths, emails, secrets, or stale files."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[2]

TEXT_EXTENSIONS = {
    ".py", ".sh", ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".jinja", ".cff",
}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "outputs"}
ALLOWED_PUBLIC_EMAILS = {
    "shuang.liang@imperial.ac.uk",
}

# Generic hygiene patterns only — never embed personal identifiers, private
# emails, or internal cluster hostnames in public source code. Optional extra
# regexes may be supplied via ACCEPTMOE_AUDIT_EXTRA_PATTERNS (newline-separated).
FORBIDDEN_PATTERNS = [
    (r"(?:^|[\s\"'=:(])/homes/[a-zA-Z0-9_.-]+", "private home path"),
    (r"(?:^|[\s\"'=:(])/home/[a-zA-Z0-9_.-]+", "private home path"),
    (r"(?:^|[\s\"'=:(])/Users/[a-zA-Z0-9_.-]+", "private macOS home path"),
    (r"(?:^|[\s\"'=:(])/data/[a-zA-Z0-9_.-]+", "private cluster data path"),
    (r"(?:^|[\s\"'=:(])/scratch/[a-zA-Z0-9_.-]+", "private scratch path"),
    (r"(?:^|[\s\"'=:(])/lus/[a-zA-Z0-9_.-]+", "private cluster storage path"),
    (r"\b[a-zA-Z0-9_-]+\.doc\.ic\.ac\.uk\b", "internal university host FQDN"),
    (r"BEGIN (?:OPENSSH|RSA|EC|DSA|PGP) PRIVATE KEY", "private key material"),
    (r"\b(?:ghp|gho|github_pat|hf|sk)_[A-Za-z0-9_]{20,}\b", "credential token"),
    (r"REVIEW_ONLY_NOTICE", "stale review-only notice reference"),
    (r"acceptmoe-anonymous-supplement", "stale anonymous package name"),
]
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

REQUIRED_FILES = [
    "LICENSE",
    "README.md",
    "CITATION.cff",
    "THIRD_PARTY_NOTICES.md",
    "pyproject.toml",
    "requirements-tested.txt",
    "demos/run_demo.sh",
    "demos/demo_cpu_walkthrough.py",
    "demos/record_side_by_side_demo.py",
    "scripts/figures/plot_all_figures.py",
    "scripts/reproduction/aggregate_results.py",
    "scripts/reproduction/check_reported.py",
    "scripts/reproduction/run_experiments.py",
    "docs/PROVENANCE.md",
    "docs/EXTENDED_RESULTS.md",
]


def iter_text_files(root: Path):
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.relative_to(root).parts):
            continue
        if path.suffix.lower() in TEXT_EXTENSIONS or path.name in {"LICENSE"}:
            yield path


def _extra_patterns() -> list[tuple[str, str]]:
    raw = os.environ.get("ACCEPTMOE_AUDIT_EXTRA_PATTERNS", "").strip()
    if not raw:
        return []
    return [(line.strip(), "custom private pattern") for line in raw.splitlines() if line.strip()]


def audit(root: Path = ROOT) -> dict:
    missing = [rel for rel in REQUIRED_FILES if not (root / rel).is_file()]
    hits = []
    self_path = Path(__file__).resolve()
    patterns = FORBIDDEN_PATTERNS + _extra_patterns()
    for path in iter_text_files(root):
        is_self = path.resolve() == self_path
        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if not is_self:
                for pattern, reason in patterns:
                    if re.search(pattern, line, flags=re.IGNORECASE):
                        hits.append({
                            "file": path.relative_to(root).as_posix(),
                            "line": lineno,
                            "reason": reason,
                            "excerpt": line.strip()[:120],
                        })
            for m in EMAIL_RE.finditer(line):
                email = m.group(0).lower()
                if email not in ALLOWED_PUBLIC_EMAILS and not email.endswith("@example.com"):
                    hits.append({
                        "file": path.relative_to(root).as_posix(),
                        "line": lineno,
                        "reason": "unexpected email address",
                        "excerpt": line.strip()[:120],
                    })
    return {
        "pass": not missing and not hits,
        "missing_required_files": missing,
        "privacy_or_hygiene_hits": hits,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit public repository hygiene, privacy, and required files."
    )
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root to audit.")
    args = parser.parse_args()
    report = audit(args.root)
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
