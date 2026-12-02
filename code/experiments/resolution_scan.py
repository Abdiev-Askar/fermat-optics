from pathlib import Path
import csv
import json
import sys

if "__file__" in globals():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fermat_optics.api import resolution_scan

CASE = "mirror"
H_VALUES = (1.0, 0.5, 0.25)
Q_VALUES = (1, 3, 7)
OUTPUT = Path("results")


def main():
    rows = resolution_scan(CASE, h_values=H_VALUES, q_values=Q_VALUES)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (OUTPUT / f"{CASE}_resolution.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list, tuple))
                          else value for key, value in row.items()} for row in rows)
    return rows


if __name__ == "__main__":
    results = main()
