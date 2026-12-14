"""Read-only audit of the completed JavaBackports V4 CSVs; no network calls.
Run from the repository root: python audit_full_extraction.py
Writes results/audit_full_v4.txt (the existing V4 CSVs are never modified).
"""
from pathlib import Path
import argparse
import io
import math
import pandas as pd

KEY = ['Project', 'Original Commit', 'Backport Commit']
SOURCE = ['original_repo', 'Original Commit', 'original_parent_sha']


def audit(results):
    names = ['enriched_dataset_full_v4.csv', 'rq2_divergence_metrics_full_v4_files.csv',
             'rq1_patch_metrics_full_v4_files.csv', 'extraction_review_full_v4.csv']
    obs, details, patch, review = [pd.read_csv(results / n, dtype=str, keep_default_na=False) for n in names]
    out = io.StringIO()
    issues = []

    def say(*args):
        print(*args, file=out)

    def show(title, frame):
        say('\n--- ' + title + ' ---')
        say(frame.to_string(index=False) if isinstance(frame, pd.DataFrame) else frame.to_string())

    def check(condition, message):
        if not condition:
            issues.append(message)

    def number(x):
        return float(x) if x not in ('', None) else None

    def same(a, b):
        a, b = number(a), number(b)
        return (a is None and b is None) or (a is not None and b is not None and
               math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12))

    def keyset(frame, cols):
        return set(frame[cols].itertuples(index=False, name=None))

    say('JavaBackports V4 extraction audit')
    say('Observation rows:', len(obs), '| RQ2 file rows:', len(details), '| RQ1 deduplicated file rows:', len(patch))
    check(len(obs) == 474, 'Expected 474 observation rows')
    check(not obs.duplicated(KEY).any(), 'Duplicate observation keys')
    check(not details.duplicated(KEY + ['filename']).any(), 'Duplicate RQ2 file keys')
    check(not patch.duplicated(SOURCE + ['filename']).any(), 'Duplicate RQ1 file keys')
    check(keyset(details, KEY) <= keyset(obs, KEY), 'Orphan RQ2 file keys')
    check(keyset(patch, SOURCE) <= keyset(obs, SOURCE), 'Orphan RQ1 source keys')
    check(keyset(review, KEY) == keyset(obs[obs.pipeline_status != 'COMPLETE'], KEY), 'Review CSV and observation statuses disagree')
    check(obs.rq1_status.eq('OK').all(), 'Not all RQ1 rows are OK')
    check(obs.all_four_verified.str.lower().eq('true').all(), 'Not all four commits/parents were verified')
    for status in ['pipeline_status', 'rq1_status', 'rq2_status', 'context_status']:
        show(status, obs[status].value_counts(dropna=False))
    show('RQ2 statuses by project', pd.crosstab(obs.Project, obs.rq2_status))
    show('RQ2 statuses by adaptation type', pd.crosstab(obs.Type, obs.rq2_status))
    show('Context statuses by adaptation type', pd.crosstab(obs.Type, obs.context_status))

    ineligible = obs[obs.rq2_status == 'NO_ELIGIBLE_FILES'].copy()
    cols = ['Project', 'Type', 'files_changed', 'java_files_changed', 'new_java_files_excluded']
    show('All observations without eligible Java baselines', ineligible[cols + ['Backport Commit']])
    say('No affected Java files:', int(pd.to_numeric(ineligible.java_files_changed).eq(0).sum()))
    say('Affected Java files, all excluded:', int((pd.to_numeric(ineligible.java_files_changed).gt(0) &
        pd.to_numeric(ineligible.java_files_changed).eq(pd.to_numeric(ineligible.new_java_files_excluded))).sum()))
    show('Original file statuses among excluded baselines', details[details.comparison_status == 'NO_ORIGINAL_BASELINE'].original_change_status.value_counts())

    missing = details[details.comparison_status == 'TARGET_PATH_404']
    path_cols = KEY + ['backport_repo', 'backport_parent_sha', 'original_path', 'target_path_used', 'path_mapping']
    say('\nUnresolved target paths:', len(missing), '| affected observations:', len(keyset(missing, KEY)))
    show('All unresolved paths (including partial coverage)', missing[path_cols])
    show('Unresolved paths grouped by target repository', missing.groupby('backport_repo').size())
    show('File-level context statuses and errors', details.groupby(['context_status', 'context_error'], dropna=False).size())
    ctx = details[details.context_error != '']
    size_cols = KEY + ['original_path', 'target_path_used', 'source_normalized_lines', 'target_normalized_lines', 'context_status', 'context_error']
    show('Context failures (normalised line counts are not raw alignment sizes)', ctx[size_cols])
    show('Other whole-file retrieval errors', details[~details.comparison_status.isin(['OK', 'NO_ORIGINAL_BASELINE', 'TARGET_PATH_404'])][KEY + ['original_path', 'comparison_status', 'error']])

    for col in ['comparison_coverage', 'context_comparison_coverage']:
        n = pd.to_numeric(obs[col], errors='coerce')
        flag = n.notna() & n.lt(1) & n.gt(0)
        show('Partial ' + col, obs.loc[flag, KEY + ['Type', 'eligible_java_files', col]])

    # Recompute V3 aggregation semantics independently from the CSV file rows.
    dgroups = {k: g for k, g in details.groupby(KEY, sort=False)}
    pgroups = {k: g for k, g in patch.groupby(SOURCE, sort=False)}
    for _, row in obs.iterrows():
        k = tuple(row[c] for c in KEY)
        sk = tuple(row[c] for c in SOURCE)
        d = dgroups.get(k, details.iloc[:0])
        p = pgroups.get(sk, patch.iloc[:0])
        if row.rq1_status == 'OK':
            add = pd.to_numeric(p.additions, errors='raise').sum()
            delete = pd.to_numeric(p.deletions, errors='raise').sum()
            check(same(row.files_changed, len(p)), f'{k}: original file count mismatch')
            check(same(row.lines_added, add) and same(row.lines_deleted, delete) and same(row.lines_changed, add + delete), f'{k}: original line counts mismatch')
            check(same(row.java_files_changed, len(d)), f'{k}: Java detail count mismatch')
        eligible = d[d.comparison_status != 'NO_ORIGINAL_BASELINE']
        valid = eligible[eligible.comparison_status == 'OK']
        absent = eligible[eligible.comparison_status == 'TARGET_PATH_404']
        context = eligible[eligible.context_status == 'OK']
        errors = len(eligible) - len(valid) - len(absent)
        ctx_errors = ((~eligible.comparison_status.isin(['OK', 'TARGET_PATH_404'])) |
            (eligible.comparison_status.eq('OK') & ~eligible.context_status.isin(['OK', 'NO_LINE_EDITS', 'EMPTY_NORMALIZED_CONTEXT']))).sum()
        for col, val in {'eligible_java_files': len(eligible), 'new_java_files_excluded': len(d)-len(eligible),
                         'comparable_java_files': len(valid), 'unresolved_target_paths': len(absent),
                         'file_comparison_errors': errors, 'context_comparable_files': len(context),
                         'context_file_errors': ctx_errors,
                         'target_path_404_count': eligible.same_path_status.eq('PATH_404').sum(),
                         'comparison_coverage': len(valid)/len(eligible) if len(eligible) else None,
                         'context_comparison_coverage': len(context)/len(eligible) if len(eligible) else None}.items():
            check(same(row[col], val), f'{k}: {col} mismatch')
        for subset, value_col, prefix, err in [(valid, 'line_divergence', 'line', errors),
                                                (context, 'context_line_divergence', 'context', ctx_errors)]:
            values = pd.to_numeric(subset[value_col], errors='coerce')
            check(values.notna().all() and values.between(0, 1).all(), f'{k}: invalid {value_col}')
            for agg in ['mean', 'max']:
                expected = getattr(values, agg)() if len(values) and not err else None
                check(same(row[f'{agg}_{prefix}_divergence'], expected), f'{k}: {agg}_{prefix}_divergence mismatch')

    say('\n--- Integrity checks ---')
    say('Issues:', len(issues))
    for issue in issues:
        say(issue)
    if not issues:
        say('All implemented consistency checks passed (not independent source-code validation).')
    return out.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path(__file__).resolve().parent / 'results')
    args = parser.parse_args()
    report = audit(args.results)
    output = args.results / 'audit_full_v4.txt'
    output.write_text(report, encoding='utf-8')
    print(report)
    print('Saved:', output)


if __name__ == '__main__':
    main()
