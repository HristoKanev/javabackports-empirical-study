"""Pilot check for JavaBackports commit and parent availability via GitHub."""
import argparse
import os
from functools import lru_cache
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
TARGET_REPOS = {
    "druid": "apache/druid",
    "elasticsearch": "elastic/elasticsearch",
    "hadoop": "apache/hadoop",
    "kafka": "apache/kafka",
    "jdk8u-dev": "openjdk/jdk8u-dev",
    "jdk11u-dev": "openjdk/jdk11u-dev",
    "jdk17u-dev": "openjdk/jdk17u-dev",
    "jdk21u-dev": "openjdk/jdk21u-dev",
}

SESSION = requests.Session()
SESSION.headers.update({"Accept": "application/vnd.github+json"})
if os.environ.get("GITHUB_TOKEN"):
    SESSION.headers["Authorization"] = "Bearer " + os.environ["GITHUB_TOKEN"]


class RateLimitError(Exception):
    pass


@lru_cache(maxsize=None)
def get_commit(repo, sha):
    """Return status and commit metadata (not the source tree)."""
    url = f"https://api.github.com/repos/{repo}/git/commits/{sha}"
    try:
        response = SESSION.get(url, timeout=30)
    except requests.RequestException as exc:
        return f"NETWORK_ERROR: {exc.__class__.__name__}", None

    if response.status_code == 429 or (
        response.status_code == 403 and (
            response.headers.get("X-RateLimit-Remaining") == "0"
            or "rate limit" in response.text.lower()
            or response.headers.get("Retry-After") is not None
        )
    ):
        raise RateLimitError("GitHub rate limit reached. Retry later or use a token.")

    if response.status_code != 200:
        return f"HTTP_{response.status_code}", None

    try:
        data = response.json()
        if data.get("sha", "").lower() != sha.lower():
            return "SHA_MISMATCH", None
        return "OK", data
    except (ValueError, AttributeError):
        return "INVALID_RESPONSE", None


def verify(repo_candidates, sha):
    """Check commit and, if unambiguous, its parent independently."""
    status, data = "NOT_CHECKED", None
    attempts = []
    repo = repo_candidates[0]
    for repo in repo_candidates:
        status, data = get_commit(repo, sha)
        attempts.append(f"{repo}: {status}")
        if status != "HTTP_404":
            break

    result = {
        "repo": repo, "commit_status": status, "parent_sha": "",
        "parent_count": None, "parent_status": "NOT_CHECKED",
        "attempts": "; ".join(attempts),
    }
    if status != "OK":
        return result

    parents = data.get("parents", [])
    result["parent_count"] = len(parents)
    if len(parents) != 1:
        result["parent_status"] = "NO_PARENT" if not parents else "MERGE_COMMIT"
        return result

    parent = parents[0]["sha"]
    result["parent_sha"] = parent
    result["parent_status"], _ = get_commit(repo, parent)
    return result


def run(per_project):
    df = pd.read_csv(ROOT / "dataset" / "all_projects_combined.csv", dtype=str)
    df.columns = df.columns.str.strip()
    required = ["Project", "Original Version", "Original Commit",
                "Backport Version", "Backport Commit", "Type"]
    if df[required].isna().any().any():
        raise ValueError("Missing values in required columns")
    for col in required:
        df[col] = df[col].str.strip()
    for col in ["Original Commit", "Backport Commit"]:
        if not df[col].str.fullmatch(r"[0-9a-fA-F]{40}").all():
            raise ValueError(f"Invalid full SHA in {col}")
    unknown = set(df["Project"]) - TARGET_REPOS.keys()
    if unknown:
        raise ValueError(f"Unmapped repositories: {sorted(unknown)}")

    # Deterministic pilot, selected without looking at adaptation type.
    pilot = df.groupby("Project", sort=True).head(per_project)
    records = []
    output = ROOT / "results" / "commit_verification_pilot.csv"
    output.parent.mkdir(exist_ok=True)
    print(f"Checking {len(pilot)} backport instances across {pilot['Project'].nunique()} repositories")
    try:
        for i, (_, row) in enumerate(pilot.iterrows(), start=1):
            project = row["Project"]
            target = TARGET_REPOS[project]
            if project.startswith("jdk"):
                if row["Original Version"] != "jdk":
                    raise ValueError(f"Unexpected OpenJDK source: {row['Original Version']}")
                original_repos = ["openjdk/jdk"]
                # Update projects may use a development and a release repository.
                release_repo = target.removesuffix("-dev")
                target_repos = [target, release_repo]
                if row["Backport Version"] == release_repo.split("/")[-1]:
                    target_repos.reverse()
            else:
                original_repos = target_repos = [target]

            original = verify(original_repos, row["Original Commit"])
            backport = verify(target_repos, row["Backport Commit"])
            record = row.to_dict()
            for prefix, result in [("original", original), ("backport", backport)]:
                record.update({f"{prefix}_{key}": value for key, value in result.items()})
            record["all_four_verified"] = all(
                result[key] == "OK"
                for result in (original, backport)
                for key in ("commit_status", "parent_status")
            )
            records.append(record)
            print(f"[{i}/{len(pilot)}] {project}: original={original['commit_status']}, "
                  f"original parent={original['parent_status']}, "
                  f"backport={backport['commit_status']}, "
                  f"backport parent={backport['parent_status']}")
    except RateLimitError as exc:
        print(f"\nStopped: {exc}")
    finally:
        if records:
            results = pd.DataFrame(records)
            results.to_csv(output, index=False)
            print("\n--- PILOT SUMMARY ---")
            print(f"Instances completed: {len(results)}/{len(pilot)}")
            print(f"All four commits verified: {results['all_four_verified'].sum()}")
            print(f"Instances requiring investigation: {(~results['all_four_verified']).sum()}")
            print(results.groupby("Project")["all_four_verified"].agg(["count", "sum"]).to_string())
            print(f"Saved: {output}")
        else:
            print("No completed observations; no new output file written.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-project", type=int, default=1)
    args = parser.parse_args()
    if args.per_project < 1:
        parser.error("--per-project must be positive")
    run(args.per_project)
