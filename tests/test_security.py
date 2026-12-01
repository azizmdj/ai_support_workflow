"""Secrets stay out of the repo and the config, and tests can never reach the network."""

import re
import socket

import pytest

from triage_agent import REPO_ROOT


def test_no_api_keys_in_the_repo():
    # sk-[A-Za-z0-9_-]{20,}, but only at the start of a token: "mcp-ask-questions-..." in a docs URL is not a key.
    """No API-key-shaped string is committed anywhere in the repo."""
    pattern = re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{20,}")
    text_suffixes = {".py", ".md", ".yaml", ".yml", ".jsonl", ".json", ".html", ".css", ".txt", ".toml"}
    files = [REPO_ROOT / name for name in ("Dockerfile", "docker-compose.yml", "README.md")]
    for folder in ("src", "pack", "tests", "docs", ".github"):
        files += [p for p in (REPO_ROOT / folder).rglob("*") if p.is_file() and p.suffix in text_suffixes]
    for name in ("Dockerfile", "docker-compose.yml", "README.md", ".github/workflows/ci.yml"):
        assert (REPO_ROOT / name).is_file(), name  # the scan must really cover these
    offenders = [str(p.relative_to(REPO_ROOT)) for p in files
                 if pattern.search(p.read_text(encoding="utf-8", errors="ignore"))]
    assert offenders == []


def test_env_files_are_gitignored():
    """.env files are ignored by git."""
    lines = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".env" in lines and "*.env" in lines


def test_shipped_routing_is_offline(config):
    assert config.models.default_route == ["fake"]
    assert {p.api_key_env for p in config.models.providers.values()} >= {"OPENAI_API_KEY", "ANTHROPIC_API_KEY"}
    assert all("api_key" not in p.model_dump(exclude_none=True) for p in config.models.providers.values())


def test_loopback_socketpair_works_but_outbound_fails():
    """Tests cannot open network connections; only the in-process loopback pair works."""
    a, b = socket.socketpair()
    a.sendall(b"ok")
    assert b.recv(2) == b"ok"
    a.close(), b.close()
    with pytest.raises(OSError):
        socket.create_connection(("93.184.216.34", 80))
    with pytest.raises(OSError):
        socket.socket(socket.AF_INET, socket.SOCK_STREAM)
