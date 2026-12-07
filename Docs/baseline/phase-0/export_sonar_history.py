"""Export the measure history of one SonarCloud branch (api/measures/search_history).

Usage: python Docs/baseline/phase-0/export_sonar_history.py --branch develop --out Docs/baseline/phase-0/sonar-measures-history.json
Reads SONAR_TOKEN from the environment; never writes it.
"""
import argparse
import json
import os
import urllib.parse
import urllib.request
from datetime import datetime, timezone

HOST = "https://sonarcloud.io"
PROJECT = "DieguinFC_dream-ml-refactor"
METRICS = [
    "ncloc", "bugs", "vulnerabilities", "code_smells", "security_hotspots", "coverage",
    "duplicated_lines_density", "complexity", "cognitive_complexity", "lines_to_cover", "uncovered_lines",
]


def get(path, token, **params):
    request = urllib.request.Request(f"{HOST}/{path}?{urllib.parse.urlencode(params)}")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch", default="develop")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    token = os.environ.get("SONAR_TOKEN")
    measures, page = [], 1
    while True:
        data = get("api/measures/search_history", token, component=PROJECT, branch=args.branch,
                   metrics=",".join(METRICS), ps=1000, p=page)
        if not measures:
            measures = data["measures"]
        else:
            for old, new in zip(measures, data["measures"]):
                old["history"].extend(new["history"])
        if page * 1000 >= data["paging"]["total"]:
            break
        page += 1
    payload = {
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "project": PROJECT,
        "branch": args.branch,
        "measures": measures,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    print(f"Wrote {args.out}: {len(measures[0]['history']) if measures else 0} analyses")


if __name__ == "__main__":
    main()
