"""Binary size, codesign, zero-libc, instruction-safety, path-leak, and manifest hygiene tests."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BINARY = REPO_ROOT / "build" / "silicon_ppmlhdfe"
MANIFEST_PATH = REPO_ROOT / "data" / "manifest.json"
MAX_BINARY_BYTES = 65536  # 64 KiB budget
ALLOWED_DYLIB = "/usr/lib/libSystem.B.dylib"

# Generic absolute home-directory path-leak and personal-email detectors (built dynamically to avoid self-hits)
HOME_PATH_RE = re.compile(r"(?:" + "/" + r"Users/[A-Za-z0-9_.-]+/|" + "/" + r"home/[A-Za-z0-9_.-]+/)")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
ALLOWED_EMAIL_DOMAINS = {"users.noreply.github.com", "example.com"}
TEXT_SUFFIXES = {".py", ".c", ".h", ".sh", ".md", ".toml", ".json", ".txt"}


def test_binary_size_within_64kib() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY} (run scripts/verify.sh to emit it)"
    size = BINARY.stat().st_size
    assert size <= MAX_BINARY_BYTES, f"Binary too large: {size} bytes > {MAX_BINARY_BYTES} bytes"


def test_binary_codesign_valid() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY}"
    proc = subprocess.run(["codesign", "-vvv", str(BINARY)], capture_output=True, text=True)
    assert proc.returncode == 0, f"codesign -vvv failed: {proc.stderr.strip()}"


def test_binary_zero_undefined_symbols_and_third_party_libs() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY}"
    nm = subprocess.run(["nm", "-u", str(BINARY)], capture_output=True, text=True)
    assert nm.returncode == 0, f"nm -u failed (rc={nm.returncode}): {nm.stderr.strip()}"
    undef = [line.strip() for line in nm.stdout.splitlines() if line.strip()]
    assert undef == [], f"Binary must have zero undefined external symbols, found: {undef}"

    # Verify zero indirect symbol table stubs and zero indirect BLR calls in disassembly
    ot_i = subprocess.run(["otool", "-Iv", str(BINARY)], capture_output=True, text=True, check=True)
    stub_lines = [
        line.strip()
        for line in ot_i.stdout.splitlines()
        if line.strip() and not line.strip().startswith(str(BINARY))
    ]
    assert stub_lines == [], f"Unexpected indirect symbol stubs: {stub_lines}"

    ot_tv = subprocess.run(["otool", "-tv", str(BINARY)], capture_output=True, text=True, check=True)
    blr_lines = [line for line in ot_tv.stdout.splitlines() if re.search(r"\bblr\b", line)]
    assert blr_lines == [], f"Unexpected indirect BLR calls found: {blr_lines[:5]}"

    ot = subprocess.run(["otool", "-L", str(BINARY)], capture_output=True, text=True, check=True)
    lines = [line.strip() for line in ot.stdout.splitlines() if line.strip()]
    deps = [line.split(" (", 1)[0] for line in lines[1:]]
    assert deps == [ALLOWED_DYLIB], f"Unexpected linked libraries: {deps}"


def test_binary_zero_mov_reg_sp_instructions() -> None:
    """Guard against ARM64 `mov x*, sp` bugs caused by confusing XZR=31 with SP=31."""
    assert BINARY.is_file(), f"Missing binary: {BINARY}"
    ot = subprocess.run(["otool", "-tv", str(BINARY)], capture_output=True, text=True, check=True)
    bad = [line for line in ot.stdout.splitlines() if re.search(r"\bmov\s+x\d+,\s*sp\b", line)]
    assert bad == [], "Unexpected `mov x*, sp` instructions found:\n" + "\n".join(bad[:10])


def test_no_github_workflows_directory() -> None:
    workflows_dir = REPO_ROOT / ".github" / "workflows"
    assert not workflows_dir.exists(), f"Forbidden hosted CI directory exists: {workflows_dir}"


def test_no_local_home_path_or_email_leaks() -> None:
    skip_dirs = {".git", ".venv", "__pycache__", "build", ".pytest_cache", ".ruff_cache"}
    leaks: list[str] = []
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(REPO_ROOT)
        if any(part in skip_dirs for part in rel.parts):
            continue
        if path.suffix not in TEXT_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), 1):
            if HOME_PATH_RE.search(line):
                leaks.append(f"path {rel}:{lineno}: {line.strip()[:100]}")
            for m in EMAIL_RE.finditer(line):
                domain = m.group(0).split("@", 1)[1].lower()
                if domain not in ALLOWED_EMAIL_DOMAINS:
                    leaks.append(f"email {rel}:{lineno}: {m.group(0)}")
    assert leaks == [], "Local home path or personal email leak(s) detected:\n" + "\n".join(leaks)


def test_manifest_sha256_receipts_match() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    files = manifest.get("files", [])
    assert len(files) >= 4, f"Expected >= 4 manifest datasets, got {len(files)}"
    for entry in files:
        rel_path = entry["file"]
        target = REPO_ROOT / rel_path
        assert target.is_file(), f"Manifest file missing on disk: {target}"
        actual_size = target.stat().st_size
        assert actual_size == entry["size_bytes"], (
            f"Size mismatch for {rel_path}: actual={actual_size}, expected={entry['size_bytes']}"
        )
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        assert digest == entry["sha256"], (
            f"SHA-256 mismatch for {rel_path}: actual={digest}, expected={entry['sha256']}"
        )
