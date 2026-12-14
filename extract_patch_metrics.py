"""RQ1 pilot: extract original-commit size and file/directory scope from GitHub."""
import argparse
import os
from pathlib import Path, PurePosixPath

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
SESSION = requests.Session()
SESSION.headers.update({"Accept": "application/vnd.github+json"})
if os.getenv("GITHUB_TOKEN"):
    SESSION.headers["Authorization"] = "Bearer " + os.environ["GITHUB_TOKEN"]

class RateLimitError(Exception):
    pass


def fetch_commit(repo, sha, parent_sha):
    """Retrieve all available file pages and check parent and diff consistency."""
    url = f"https://api.github.com/repos/{repo}/commits/{sha}"
    files = []
    first = None
    seen = set()
    while url:
        if url in seen:
            raise ValueError("Repeated pagination URL")
        seen.add(url)
        response = SESSION.get(url, timeout=45)
        if response.status_code == 429 or (response.status_code == 403 and (
            response.headers.get("X-RateLimit-Remaining") == "0"
            or "rate limit" in response.text.lower()
            or response.headers.get("Retry-After") is not None
        )):
            raise RateLimitError("GitHub rate limit reached")
        response.raise_for_status()
        data = response.json()
        if data.get("sha", "").lower() != sha.lower():
            raise ValueError("Commit SHA mismatch")
        if [p["sha"].lower() for p in data["parents"]] != [parent_sha.lower()]:
            raise ValueError("Parent SHA mismatch or merge commit")
        if first is None:
            first = data
        files.extend(data["files"])
        url = response.links.get("next", {}).get("url")
    if len(files) >= 3000:
        raise ValueError("GitHub file limit reached; use local Git")
    if len({f["filename"] for f in files}) != len(files):
        raise ValueError("Duplicate file entries")
    for key in ("additions", "deletions"):
        if sum(f[key] for f in files) != first["stats"][key]:
            raise ValueError(f"File-level {key} do not match commit totals")
    return first, files


def calculate_metrics(data, files):
    java = [f for f in files if f["filename"].endswith(".java")
            or f.get("previous_filename", "").endswith(".java")]
    # Use both paths for renamed Java files; this is directory dispersion,
    # NOT the number of Java package declarations.
    java_paths = {p for f in java for p in
                  (f["filename"], f.get("previous_filename", "")) if p.endswith(".java")}
    additions = data["stats"]["additions"]
    deletions = data["stats"]["deletions"]
    return {
        "lines_added": additions,
        "lines_deleted": deletions,
        "lines_changed": additions + deletions,
        "files_changed": len(files),
        "java_files_changed": len(java),
        "java_lines_changed": sum(f["additions"] + f["deletions"] for f in java),
        "directories_changed": len({str(PurePosixPath(f["filename"]).parent) for f in files}),
        "java_directories_changed": len({str(PurePosixPath(p).parent) for p in java_paths}),
        "renamed_files": sum(f["status"] == "renamed" for f in files),
        "original_author_date": data["commit"]["author"]["date"],
        "original_committer_date": data["commit"]["committer"]["date"],
    }


def run(input_path, output_path):
    df = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    required = {"Project", "Original Commit", "Backport Commit", "Type",
                "original_repo", "original_parent_sha", "original_commit_status",
                "original_parent_status"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(df.columns))}")
    if df.empty:
        raise ValueError("Empty input file")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records, file_records, cache = [], [], {}
    for i, row in enumerate(df.to_dict("records"), 1):
        result = dict(row)
        result["rq1_status"] = "NOT_VERIFIED"
        result["rq1_error"] = ""
        stop = False
        if row["original_commit_status"] == row["original_parent_status"] == "OK":
            key = (row["original_repo"], row["Original Commit"], row["original_parent_sha"])
            try:
                if key not in cache:
                    data, files = fetch_commit(*key)
                    cache[key] = (calculate_metrics(data, files), files)
                metrics, files = cache[key]
                result.update(metrics)
                result["rq1_status"] = "OK"
                # Preserve one file-level record per unique source commit, for RQ2.
                if not any(r["original_repo"] == key[0] and r["Original Commit"] == key[1]
                           for r in file_records):
                    for f in files:
                        file_records.append({"original_repo": key[0], "Original Commit": key[1],
                                             "original_parent_sha": key[2],
                                             "filename": f["filename"],
                                             "previous_filename": f.get("previous_filename", ""),
                                             "status": f["status"], "additions": f["additions"],
                                             "deletions": f["deletions"]})
            except RateLimitError as exc:
                result.update(rq1_status="RATE_LIMIT", rq1_error=str(exc))
                stop = True
            except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
                result.update(rq1_status="ERROR", rq1_error=str(exc))
        records.append(result)
        print(f"[{i}/{len(df)}] {row['Project']}: {result['rq1_status']}"
              + (f" | {result['lines_changed']} lines, {result['files_changed']} files, "
                 f"{result['java_directories_changed']} Java directories"
                 if result['rq1_status'] == 'OK' else f" | {result['rq1_error']}"))
        if stop:
            break
    results = pd.DataFrame(records)
    results.to_csv(output_path, index=False)
    files_path = output_path.with_name(output_path.stem + "_files.csv")
    pd.DataFrame(file_records, columns=["original_repo", "Original Commit", "original_parent_sha",
        "filename", "previous_filename", "status", "additions", "deletions"]).to_csv(files_path, index=False)
    print("\n--- RQ1 PILOT SUMMARY ---")
    print(f"Input observations: {len(df)}; attempted: {len(results)}")
    print(results['rq1_status'].value_counts().to_string())
    cols = ["Project", "Type", "lines_changed", "files_changed", "java_files_changed", "java_directories_changed"]
    print(results.reindex(columns=cols).to_string(index=False))
    print(f"Saved: {output_path}\nSaved: {files_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results" / "commit_verification_pilot.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "rq1_patch_metrics_pilot.csv")
    args = parser.parse_args()
    run(args.input, args.output)
