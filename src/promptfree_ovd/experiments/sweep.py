"""Cartesian or coupled sweeps reuse the same single-experiment lifecycle."""

import copy, itertools
from .runner import run


def expand_sweep(config: dict) -> list[dict]:
    spec = config.get("sweep")
    if not spec:
        raise ValueError("No sweep is registered for this ID")
    settings = (
        spec["coupled"] if "coupled" in spec else [dict(zip(spec, vals)) for vals in itertools.product(*spec.values())]
    )
    results = []
    for change in settings:
        child = copy.deepcopy(config)
        child.pop("sweep")
        suffix = []
        for key, value in change.items():
            section, name = key.split(".")
            child[section][name] = value
            suffix.append(name + "-" + str(value).replace(".", "p"))
        child["id"] = config["id"] + "__" + "_".join(suffix)
        results.append(child)
    return results


def execute_sweep(config: dict, dry_run: bool = False) -> list:
    return [run(c, dry_run=dry_run) for c in expand_sweep(config)]
