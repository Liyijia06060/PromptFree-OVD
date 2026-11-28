"""Measured-result tables never substitute paper-reported values."""

from .runner import find_run
from promptfree_ovd.utils.io import read_json


def collect(ids: list[str], outputs: str = "outputs") -> list[dict]:
    rows = []
    for id in ids:
        try:
            root = find_run(id, outputs, stage="evaluate")
            m = read_json(root / "metrics.json")
            h = m["hallu"]
            a = m[m["official_api"]]
            rows.append(
                {
                    "experiment": id,
                    "status": "measured",
                    "AP": a.get("AP"),
                    "APs": a.get("APs"),
                    "APr": a.get("APr"),
                    "APc": a.get("APc"),
                    "APf": a.get("APf"),
                    "HOR": h["HOR"],
                    "FPPI": h["FPPI"],
                    "images": m["evaluation_images"],
                    "run": str(root),
                }
            )
        except FileNotFoundError:
            rows.append({"experiment": id, "status": "not_run"})
    return rows


def markdown(rows: list[dict]) -> str:
    fields = ["experiment", "status", "AP", "APs", "HOR", "FPPI", "images"]

    def cell(row, k):
        v = row.get(k, "—")
        return f"{v * 100:.2f}" if isinstance(v, float) and k in ["AP", "APs", "HOR"] else str(v)

    return (
        "| "
        + " | ".join(fields)
        + " |\n| "
        + " | ".join(["---"] * len(fields))
        + " |\n"
        + "\n".join("| " + " | ".join(cell(r, k) for k in fields) + " |" for r in rows)
    )
