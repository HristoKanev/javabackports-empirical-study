"""V3 pilot: retain V2 whole-file divergence; add local patch-context divergence
and original Java test-path fraction. No completed backport content is used.
Context is aligned deterministically by unit-cost line Levenshtein edit scripts.
"""
import argparse
import base64
import os
from pathlib import Path, PurePosixPath
from urllib.parse import quote

import pandas as pd
import requests
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parent
SESSION = requests.Session()
SESSION.headers.update({'Accept': 'application/vnd.github+json'})
if os.getenv('GITHUB_TOKEN'):
    SESSION.headers['Authorization'] = 'Bearer ' + os.environ['GITHUB_TOKEN']

CONTEXT_LINES = 5
MAX_ALIGNMENT_CELLS = 50_000_000  # guard for local alignment work, not whole-file V2
TEST_PATH_SEGMENTS = {"test", "tests", "testing", "testlib", "jtreg"}


class RateLimitError(Exception):
    pass


def fetch_file(repo, ref, path):
    url = f'https://api.github.com/repos/{repo}/contents/{quote(path, safe="/")}'
    response = SESSION.get(url, params={'ref': ref}, timeout=(15, 60))
    if response.status_code == 429 or (response.status_code == 403 and (
            response.headers.get('X-RateLimit-Remaining') == '0'
            or 'rate limit' in response.text.lower()
            or response.headers.get('Retry-After') is not None)):
        raise RateLimitError('GitHub API rate limit reached')
    if response.status_code == 404:
        return 'PATH_404', None
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict) or data.get('type') != 'file':
        return 'NOT_REGULAR_FILE', None
    if data.get('encoding') != 'base64' or 'content' not in data:
        return 'UNSUPPORTED_CONTENT', None
    raw = base64.b64decode(data['content'])
    if len(raw) != data.get('size'):
        return 'SIZE_MISMATCH', None
    try:
        return 'OK', raw.decode('utf-8-sig')
    except UnicodeDecodeError:
        return 'DECODE_ERROR', None


def layout_candidate(original_repo, target_repo, path):
    # JDK 8 predates the modular java.base source layout. Preserve package path.
    prefix = 'src/java.base/share/classes/'
    if (original_repo == 'openjdk/jdk' and
            target_repo in ('openjdk/jdk8u-dev', 'openjdk/jdk8u') and
            path.startswith(prefix)):
        return 'jdk/src/share/classes/' + path[len(prefix):]
    return None


def normalize(text):
    # Ignore blank lines and leading/trailing whitespace only.
    return [line.strip() for line in text.splitlines() if line.strip()]


def divergence(original, target):
    a, b = normalize(original), normalize(target)
    # Levenshtein distance in units of lines, divided by max sequence length.
    return float(Levenshtein.normalized_distance(a, b))



def is_test_path(path):
    # Path heuristic, not semantic classification. Match entire directory segments.
    return bool(path and path.endswith('.java') and
                any(part.lower() in TEST_PATH_SEGMENTS
                    for part in PurePosixPath(path).parts[:-1]))


def test_metrics(group):
    java = [f for f in group if f['filename'].endswith('.java') or
            f['previous_filename'].endswith('.java')]
    count = sum(is_test_path(f['filename']) or is_test_path(f['previous_filename']) for f in java)
    return {'test_java_files': count,
            'test_java_file_fraction': count / len(java) if java else None}


def checked_opcodes(a, b):
    if len(a) * len(b) > MAX_ALIGNMENT_CELLS:
        raise ValueError('Context alignment size limit exceeded')
    return Levenshtein.opcodes(a, b)


def edit_windows(before, after, radius=CONTEXT_LINES):
    """Use raw lines to locate source edits; insertion anchors have zero width."""
    windows = []
    for op in checked_opcodes(before, after):
        if op.tag == 'equal':
            continue
        start = max(0, op.src_start - radius)
        end = min(len(before), op.src_end + radius)
        if windows and start <= windows[-1][1]:
            windows[-1] = (windows[-1][0], max(end, windows[-1][1]))
        else:
            windows.append((start, end))
    return windows


def target_boundaries(source, target):
    """Map source line boundaries to target boundaries via one optimal alignment.
    Insertions at an internal boundary belong to the following source interval;
    trailing insertions belong to a window reaching EOF.
    """
    bounds = [None] * (len(source) + 1)
    bounds[0] = 0
    for op in checked_opcodes(source, target):
        i, j = op.src_start, op.dest_start
        if bounds[i] is None:
            bounds[i] = j
        if op.tag == 'insert':
            continue
        for k in range(i + 1, op.src_end + 1):
            if op.tag in ('equal', 'replace'):
                bounds[k] = j + (k - i)
            elif op.tag == 'delete':
                bounds[k] = j
            else:
                raise ValueError(f'Unexpected alignment operation: {op.tag}')
    if any(v is None for v in bounds) or any(a > b for a, b in zip(bounds, bounds[1:])):
        raise ValueError('Invalid alignment boundaries')
    return bounds


def context_metrics(source, original_after, target):
    before_raw, after_raw, target_raw = (t.splitlines() for t in (source, original_after, target))
    windows = edit_windows(before_raw, after_raw)
    if not windows:
        return {'context_status': 'NO_LINE_EDITS', 'context_window_count': 0}
    # Keep blank lines for coordinate alignment, but exclude them from distance.
    before = [line.strip() for line in before_raw]
    target_lines = [line.strip() for line in target_raw]
    bounds = target_boundaries(before, target_lines)
    distance = denominator = source_count = target_count = 0
    for start, end in windows:
        ts = bounds[start]
        te = len(target_lines) if end == len(before) else bounds[end]
        a = [line for line in before[start:end] if line]
        b = [line for line in target_lines[ts:te] if line]
        distance += Levenshtein.distance(a, b)
        denominator += max(len(a), len(b))
        source_count += len(a)
        target_count += len(b)
    return {'context_status': 'OK' if denominator else 'EMPTY_NORMALIZED_CONTEXT',
            'context_window_count': len(windows),
            'context_source_ranges': ';'.join(f'{a}:{b}' for a, b in windows),
            'context_source_normalized_lines': source_count,
            'context_target_normalized_lines': target_count,
            'context_edit_distance': distance, 'context_denominator': denominator,
            'context_line_divergence': distance / denominator if denominator else None}


def summarize_context(files):
    eligible = [f for f in files if f['comparison_status'] != 'NO_ORIGINAL_BASELINE']
    valid = [f for f in eligible if f.get('context_status') == 'OK']
    errors = [f for f in eligible if f['comparison_status'] not in ('OK', 'TARGET_PATH_404') or
              (f['comparison_status'] == 'OK' and f.get('context_status') not in
               ('OK', 'NO_LINE_EDITS', 'EMPTY_NORMALIZED_CONTEXT'))]
    return {'context_status': ('NO_ELIGIBLE_FILES' if not eligible else 'INCOMPLETE' if errors else
                               'OK' if valid else 'NO_COMPARABLE_CONTEXT'),
            'context_comparable_files': len(valid), 'context_file_errors': len(errors),
            'context_no_line_edits_files': sum(f.get('context_status') == 'NO_LINE_EDITS' for f in eligible),
            'context_comparison_coverage': len(valid) / len(eligible) if eligible else None,
            'mean_context_divergence': sum(f['context_line_divergence'] for f in valid) / len(valid)
                                       if valid and not errors else None,
            'max_context_divergence': max(f['context_line_divergence'] for f in valid)
                                      if valid and not errors else None}


def summarize(files):
    eligible = [f for f in files if f['comparison_status'] != 'NO_ORIGINAL_BASELINE']
    comparable = [f for f in eligible if f['comparison_status'] == 'OK']
    missing = [f for f in eligible if f['comparison_status'] == 'TARGET_PATH_404']
    exact_missing = [f for f in eligible if f.get('same_path_status') == 'PATH_404']
    mapped = [f for f in comparable if f.get('path_mapping') == 'JDK8_JAVA_BASE_LAYOUT']
    errors = len(eligible) - len(comparable) - len(missing)
    complete = bool(eligible) and errors == 0
    return {
        'rq2_status': ('NO_ELIGIBLE_FILES' if not eligible else 'INCOMPLETE' if errors
                       else 'NO_COMPARABLE_FILES' if not comparable else 'OK'),
        'eligible_java_files': len(eligible),
        'new_java_files_excluded': len(files) - len(eligible),
        'comparable_java_files': len(comparable),
        'target_path_404_count': len(exact_missing),
        'mapped_java_files': len(mapped),
        'unresolved_target_paths': len(missing),
        'unresolved_target_fraction': len(missing) / len(eligible) if complete else None,
        'file_comparison_errors': errors,
        'target_path_404_fraction': len(exact_missing) / len(eligible) if complete else None,
        'mean_line_divergence': (sum(f['line_divergence'] for f in comparable) / len(comparable)
                                 if complete and comparable else None),
        'max_line_divergence': (max(f['line_divergence'] for f in comparable)
                                if complete and comparable else None),
        'comparison_coverage': len(comparable) / len(eligible) if eligible else None,
    }


def run(input_path, files_path, output_path):
    df = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    files = pd.read_csv(files_path, dtype=str, keep_default_na=False)
    keys = ['original_repo', 'Original Commit', 'original_parent_sha']
    required = set(keys + ['Project', 'Backport Commit', 'backport_repo',
                           'backport_parent_sha', 'original_parent_status',
                           'backport_parent_status', 'rq1_status'])
    if not required.issubset(df.columns):
        raise ValueError(f'Missing input columns: {sorted(required - set(df.columns))}')
    required_files = set(keys + ['filename', 'previous_filename', 'status'])
    if not required_files.issubset(files.columns):
        raise ValueError(f'Missing file columns: {sorted(required_files - set(files.columns))}')
    file_groups = {k: g.to_dict('records') for k, g in files.groupby(keys)}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows, details, cache = [], [], {}
    stopped = False

    def cached(repo, ref, path):
        k = (repo, ref, path)
        if k not in cache:
            cache[k] = fetch_file(*k)
        return cache[k]

    for i, row in enumerate(df.to_dict('records'), 1):
        result = dict(row)
        result['rq2_error'] = ''
        result['context_status'] = 'NOT_ATTEMPTED'
        if stopped:
            result['rq2_status'] = 'NOT_ATTEMPTED_RATE_LIMIT'
        elif (row['rq1_status'] != 'OK' or row['original_parent_status'] != 'OK'
              or row['backport_parent_status'] != 'OK'):
            result['rq2_status'] = 'NOT_VERIFIED'
        else:
            group = file_groups.get(tuple(row[k] for k in keys))
            if group is None or ('files_changed' in row and len(group) != int(row['files_changed'])):
                result['rq2_status'] = 'FILE_LIST_MISMATCH'
            else:
                result.update(test_metrics(group))
                comparisons = []
                for f in group:
                    old_path = f['previous_filename'] if f['status'] == 'renamed' else f['filename']
                    if not (old_path.endswith('.java') or f['filename'].endswith('.java')):
                        continue
                    detail = {k: row[k] for k in keys + ['Project', 'Backport Commit',
                                'backport_repo', 'backport_parent_sha']}
                    detail.update(filename=f['filename'], original_path=old_path,
                                  original_change_status=f['status'],
                                  source_status='NOT_CHECKED', target_status='NOT_CHECKED',
                                  line_divergence=None, error='', same_path_status='NOT_CHECKED',
                                  target_path_used=old_path, path_mapping='NONE',
                                  is_test_java_file=is_test_path(f['filename']) or is_test_path(f['previous_filename']),
                                  context_status='NOT_ATTEMPTED', context_error='',
                                  original_after_status='NOT_CHECKED', context_line_divergence=None)
                    if f['status'] in ('added', 'copied') or not old_path.endswith('.java'):
                        detail['comparison_status'] = 'NO_ORIGINAL_BASELINE'
                        detail['context_status'] = 'NO_ORIGINAL_BASELINE'
                    else:
                        try:
                            source_status, source = cached(row['original_repo'], row['original_parent_sha'], old_path)
                            detail['source_status'] = source_status
                            if source_status != 'OK':
                                detail['comparison_status'] = 'SOURCE_ERROR'
                            else:
                                target_status, target = cached(row['backport_repo'], row['backport_parent_sha'], old_path)
                                detail['same_path_status'] = target_status
                                if target_status == 'PATH_404':
                                    candidate = layout_candidate(row['original_repo'], row['backport_repo'], old_path)
                                    if candidate:
                                        detail['target_path_used'] = candidate
                                        detail['path_mapping'] = 'JDK8_JAVA_BASE_LAYOUT'
                                        target_status, target = cached(row['backport_repo'], row['backport_parent_sha'], candidate)
                                detail['target_status'] = target_status
                                if target_status == 'PATH_404':
                                    detail['comparison_status'] = 'TARGET_PATH_404'
                                elif target_status != 'OK':
                                    detail['comparison_status'] = 'TARGET_ERROR'
                                else:
                                    detail['comparison_status'] = 'OK'
                                    detail['line_divergence'] = divergence(source, target)
                                    detail['source_normalized_lines'] = len(normalize(source))
                                    detail['target_normalized_lines'] = len(normalize(target))
                                    # Context failures must not overwrite V2 whole-file results.
                                    try:
                                        if f['status'] == 'removed':
                                            after_status, after = 'REMOVED', ''
                                        else:
                                            after_status, after = cached(row['original_repo'], row['Original Commit'], f['filename'])
                                        detail['original_after_status'] = after_status
                                        if after_status not in ('OK', 'REMOVED'):
                                            detail['context_status'] = 'ORIGINAL_AFTER_ERROR'
                                        else:
                                            detail.update(context_metrics(source, after, target))
                                    except RateLimitError as exc:
                                        detail.update(context_status='RATE_LIMIT', context_error=str(exc))
                                        stopped = True
                                    except (requests.RequestException, ValueError, TypeError, KeyError) as exc:
                                        detail.update(context_status='ERROR', context_error=str(exc))
                        except RateLimitError as exc:
                            detail.update(comparison_status='RATE_LIMIT', error=str(exc))
                            stopped = True
                        except (requests.RequestException, ValueError, TypeError, KeyError) as exc:
                            detail.update(comparison_status='ERROR', error=str(exc))
                    comparisons.append(detail)
                    if stopped:
                        break
                details.extend(comparisons)
                result.update(summarize(comparisons))
                result.update(summarize_context(comparisons))
                if stopped:
                    result['context_status'] = 'RATE_LIMIT'
                    for k in ('mean_context_divergence', 'max_context_divergence', 'context_comparison_coverage'):
                        result[k] = None
                    result['rq2_status'] = 'RATE_LIMIT'
                    result['rq2_error'] = 'Partial file list; do not use aggregate metrics'
                    for k in ('mean_line_divergence', 'max_line_divergence', 'target_path_404_fraction', 'unresolved_target_fraction', 'comparison_coverage'):
                        result[k] = None
        rows.append(result)
        print(f"[{i}/{len(df)}] {row['Project']}: {result['rq2_status']} | "
              f"compared={result.get('comparable_java_files', '-')}, "
              f"same-path misses={result.get('target_path_404_count', '-')}, "
              f"mapped={result.get('mapped_java_files', '-')}, "
              f"unresolved={result.get('unresolved_target_paths', '-')}, "
              f"mean divergence={result.get('mean_line_divergence', '-')} | "
              f"context={result.get('context_status', '-')}: {result.get('mean_context_divergence', '-')} | "
              f"test Java fraction={result.get('test_java_file_fraction', '-')}")

    out = pd.DataFrame(rows)
    out.to_csv(output_path, index=False)
    detail_path = output_path.with_name(output_path.stem + '_files.csv')
    pd.DataFrame(details).to_csv(detail_path, index=False)
    print('\n--- RQ2 PILOT SUMMARY ---')
    print(out['rq2_status'].value_counts().to_string())
    print('Context statuses:')
    print(out['context_status'].value_counts().to_string())
    cols = ['Project', 'Type', 'rq2_status', 'eligible_java_files', 'comparable_java_files',
            'target_path_404_count', 'mapped_java_files', 'unresolved_target_paths',
            'file_comparison_errors', 'mean_line_divergence', 'target_path_404_fraction', 'unresolved_target_fraction']
    print(out.reindex(columns=cols).to_string(index=False))
    print('\n--- V3 CONTEXT AND TEST METRICS ---')
    print(out.reindex(columns=['Project', 'Type', 'test_java_files', 'test_java_file_fraction',
          'context_status', 'context_comparable_files', 'context_file_errors',
          'mean_context_divergence', 'max_context_divergence', 'context_comparison_coverage']).to_string(index=False))
    print(f'Saved: {output_path}\nSaved: {detail_path}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=ROOT / 'results' / 'rq1_patch_metrics_pilot.csv')
    p.add_argument('--files', type=Path, default=ROOT / 'results' / 'rq1_patch_metrics_pilot_files.csv')
    p.add_argument('--output', type=Path, default=ROOT / 'results' / 'rq2_divergence_metrics_pilot_v3.csv')
    a = p.parse_args()
    run(a.input, a.files, a.output)
