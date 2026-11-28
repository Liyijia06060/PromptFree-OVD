"""Experiments are discovered from versioned YAML files."""

from promptfree_ovd.config import config_root, read_yaml


def list_experiments() -> list[dict]:
    return [read_yaml(p) for p in sorted((config_root() / "experiments").glob("*.yaml")) if not p.name.startswith("_")]
