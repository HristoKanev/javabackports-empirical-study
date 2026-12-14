
import pandas as pd
from pathlib import Path

# Load the combined dataset
path = Path(__file__).resolve().parent / "dataset"

df = pd.read_csv(path / "all_projects_combined.csv")
df.columns = df.columns.str.strip()

# 1. General dataset information
print("\n--- DATASET INFORMATION ---")
print("Total observations:", len(df))
print("Number of variables:", len(df.columns))
print("Available variables:", df.columns.tolist())

# 2. Preview the dataset
print("\n--- FIRST FIVE OBSERVATIONS ---")
print(df.head().to_string())

# 3. Observations per project
print("\n--- OBSERVATIONS PER PROJECT ---")
print(df["Project"].value_counts())

# 4. Distribution of complexity types
print("\n--- COMPLEXITY DISTRIBUTION ---")
print(df["Type"].value_counts())

# 5. Missing values
print("\n--- MISSING VALUES ---")
print(df.isna().sum())

# 6. Duplicate observations
print("\n--- DUPLICATE ROWS ---")
print(df.duplicated().sum())

# 7. Complexity distribution per project
print("\n--- COMPLEXITY PER PROJECT ---")
print(pd.crosstab(df["Project"], df["Type"]))

# 8. Unique original patches
print("\n--- UNIQUE ORIGINAL PATCHES ---")
print(df.groupby(["Project", "Original Commit"]).ngroups)

# 9. Patches backported to multiple releases
version_counts = df.groupby(
    ["Project", "Original Commit"]
)["Backport Version"].transform("nunique")

repeated = df[version_counts > 1]

print("\n--- PATCHES BACKPORTED TO MULTIPLE RELEASES ---")
print("Unique patches:", 
      repeated.groupby(["Project", "Original Commit"]).ngroups)
print("Total backport observations:", len(repeated))

# 10. Target versions per project
print("\n--- TARGET VERSIONS PER PROJECT ---")
print(df.groupby("Project")["Backport Version"].nunique())

# 11. Original and target versions
print("\n--- ORIGINAL VERSIONS ---")
print(df["Original Version"].value_counts())

print("\n--- BACKPORT VERSIONS ---")
print(df["Backport Version"].value_counts())

# 12. Backport date range
dates = pd.to_datetime(df["Backport Date"], errors="coerce")

print("\n--- DATE RANGE ---")
print("Earliest backport:", dates.min())
print("Latest backport:", dates.max())
print("Invalid or missing dates:", dates.isna().sum())

# 13. Verify combined dataset size
print("\n--- INDIVIDUAL CSV FILES ---")

total = 0

for file in sorted(path.glob("*.csv")):
    if file.name != "all_projects_combined.csv":
        project_df = pd.read_csv(file)
        print(file.name, ":", len(project_df))
        total += len(project_df)

print("Total across individual files:", total)
print("Combined dataset observations:", len(df))

print("\n--- REPEATED COMMITS ACROSS ALL PROJECTS ---")

print("Unique original commit hashes:",
      df["Original Commit"].nunique())

repeated = df[
    df.duplicated(
        subset=["Original Commit"],
        keep=False
    )
]

print("Repeated original commits:",
      repeated["Original Commit"].nunique())

print("Observations involving repeated commits:",
      len(repeated))

print(repeated[
    ["Project", "Original Commit", "Backport Version", "Type"]
].to_string(index=False))
print(pd.crosstab(df["Project"], df["Type"]).to_string())


# 14. Corrected RQ4 feasibility assessment

print("\n--- RQ4 FEASIBILITY ASSESSMENT ---")

# Treat OpenJDK release repositories as one software family
df["Project Family"] = df["Project"].replace({
    "jdk8u-dev": "OpenJDK",
    "jdk11u-dev": "OpenJDK",
    "jdk17u-dev": "OpenJDK",
    "jdk21u-dev": "OpenJDK"
})

# Group by software family and original commit
patch_groups = df.groupby(
    ["Project Family", "Original Commit"]
).agg(
    backport_count=("Backport Commit", "count"),
    target_count=("Backport Version", "nunique"),
    type_count=("Type", "nunique"),
    target_versions=(
        "Backport Version",
        lambda x: ", ".join(sorted(set(x.astype(str))))
    ),
    adaptation_types=(
        "Type",
        lambda x: ", ".join(sorted(set(x.astype(str))))
    )
).reset_index()

# Identify patches targeting multiple releases
multiple = patch_groups[patch_groups["target_count"] > 1]

varying = multiple[multiple["type_count"] > 1]

same = multiple[multiple["type_count"] == 1]

print("Total observations:", len(df))
print("Unique original patches:", len(patch_groups))

print("\nPatches targeting multiple releases:", len(multiple))
print("Backport observations:", multiple["backport_count"].sum())

print("\nPatches with different adaptation types:", len(varying))
print("Observations:", varying["backport_count"].sum())

print("\nPatches with identical adaptation types:", len(same))
print("Observations:", same["backport_count"].sum())

print("\n--- TARGET RELEASE COMBINATIONS ---")
print(multiple["target_versions"].value_counts())

print("\n--- PATCHES WITH DIFFERENT ADAPTATION TYPES ---")
print(varying.to_string(index=False))

# Save detailed results
matched = df.merge(
    multiple[["Project Family", "Original Commit"]],
    on=["Project Family", "Original Commit"],
    how="inner"
)

output_path = Path(__file__).resolve().parent

matched.to_csv(
    output_path / "rq4_matched_observations.csv",
    index=False
)

varying.to_csv(
    output_path / "rq4_varying_complexity.csv",
    index=False
)
