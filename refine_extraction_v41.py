"""Targeted V4.1 repair. Run beside full_extraction.py and validated V3 scripts.
Uses V4 CSVs and HTTP cache; never changes V4 outputs or checkpoints.
Only unresolved paths and failed context alignments are revisited.
"""
import argparse
import hashlib
import json
import os
import re
import sys
from collections import defaultdict, Counter
from functools import lru_cache
from pathlib import Path, PurePosixPath

import pandas as pd
import requests
import extract_divergence_metrics as dv
from full_extraction import CachedSession, PauseExtraction, digest

ROOT = Path(__file__).resolve().parent
KEY = ['Project', 'Original Commit', 'Backport Commit']
SOURCE_FILES = ['enriched_dataset_full_v4.csv', 'rq2_divergence_metrics_full_v4_files.csv',
                'extraction_manifest_full_v4.json']
LIMIT = 1_000_000_000
MIN_SIMILARITY = 0.50
MIN_SUFFIX = 3  # filename and at least two parent directories
MAX_CANDIDATES = 8


def atomic_json(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def atomic_csv(path, rows):
    tmp = path.with_suffix('.csv.tmp')
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, path)


def key(row):
    return tuple(row[c] for c in KEY)


def suffix_count(a, b):
    count = 0
    for x, y in zip(reversed(a.split('/')), reversed(b.split('/'))):
        if x != y:
            break
        count += 1
    return count


def package(text):
    m = re.search(r'^\s*package\s+([\w.]+)\s*;', text, re.M)
    return m.group(1) if m else None


class Repair:
    def __init__(self, session):
        self.session = session

    @lru_cache(maxsize=3)
    def tree_index(self, repo, parent):
        base = f'https://api.github.com/repos/{repo}/git'
        r = self.session.get(f'{base}/commits/{parent}')
        r.raise_for_status()
        obj = r.json()
        if obj['sha'].lower() != parent.lower():
            raise ValueError('Historical parent SHA mismatch')
        sha = obj['tree']['sha']
        r = self.session.get(f'{base}/trees/{sha}', params={'recursive': '1'})
        r.raise_for_status()
        obj = r.json()
        if obj['sha'] != sha or obj.get('truncated') is not False:
            return None
        index = defaultdict(list)
        for entry in obj['tree']:
            path = entry['path']
            if entry['type'] == 'blob' and entry.get('mode') in ('100644', '100755') and path.endswith('.java'):
                index[PurePosixPath(path).name].append(path)
        return index

    def find(self, d, source, occupied):
        old = d['original_path']
        name = PurePosixPath(old).name
        if name in ('module-info.java', 'package-info.java'):
            return None, None, 'SPECIAL_FILE_NO_FALLBACK', None, 0, None
        repo, parent = d['backport_repo'], d['backport_parent_sha']
        index = self.tree_index(repo, parent)
        if index is None:
            return None, None, 'TREE_TRUNCATED_OR_UNVERIFIED', None, 0, None
        paths = index.get(name, [])
        # Do not choose the most similar file from many unrelated same-name files.
        # A unique best suffix is required, or a unique same-package candidate.
        scored = [(suffix_count(old, p), p) for p in paths]
        best = max((s for s, _ in scored), default=0)
        candidates = [p for s, p in scored if s == best] if best >= MIN_SUFFIX else paths
        if not candidates or len(candidates) > MAX_CANDIDATES:
            return None, None, 'NO_CANDIDATE_OR_TOO_MANY', None, len(candidates), best
        source_package = package(source)
        eligible = []
        failed = False
        for path in sorted(candidates):
            status, text = dv.fetch_file(repo, parent, path)
            if status != 'OK':
                failed = True
                continue
            # For short suffixes require exact package identity (not default package).
            if best < MIN_SUFFIX and (not source_package or package(text) != source_package):
                continue
            eligible.append((path, text))
        if failed or len(eligible) != 1:
            return None, None, 'CANDIDATE_READ_ERROR_OR_AMBIGUOUS', None, len(candidates), best
        path, text = eligible[0]
        if path in occupied:
            return None, None, 'TARGET_ALREADY_MATCHED', None, len(candidates), best
        # Short and boilerplate files provide weak identity evidence.
        if min(len(dv.normalize(source)), len(dv.normalize(text))) < 10:
            return None, None, 'INSUFFICIENT_CONTENT', None, len(candidates), best
        similarity = 1.0 - dv.divergence(source, text)
        if similarity < MIN_SIMILARITY:
            return None, None, 'LOW_SIMILARITY', similarity, len(candidates), best
        method = 'TREE_SUFFIX' if best >= MIN_SUFFIX else 'TREE_PACKAGE'
        return path, text, method, similarity, len(candidates), best

    def source(self, d):
        status, text = dv.fetch_file(d['original_repo'], d['original_parent_sha'], d['original_path'])
        if status != 'OK':
            raise ValueError('Previously available original source returned ' + status)
        return text

    def context(self, d, source, target):
        d = dict(d)
        if d['original_change_status'] == 'removed':
            status, after = 'REMOVED', ''
        else:
            status, after = dv.fetch_file(d['original_repo'], d['Original Commit'], d['filename'])
        d['original_after_status'] = status
        if status not in ('OK', 'REMOVED'):
            d.update(context_status='ORIGINAL_AFTER_ERROR', context_error=status)
            return d
        try:
            d.update(dv.context_metrics(source, after, target), context_error='')
        except (ValueError, MemoryError, OverflowError) as exc:
            d.update(context_status='ERROR', context_error=str(exc) or type(exc).__name__)
        return d

    def fix(self, old, occupied):
        d = dict(old)
        d['v41_original_comparison_status'] = old['comparison_status']
        d['v41_original_context_status'] = old['context_status']
        source = self.source(d)
        if old['comparison_status'] == 'TARGET_PATH_404':
            path, target, status, sim, n, suffix = self.find(d, source, occupied)
            d.update(v41_matching_status=status, v41_candidate_similarity=sim,
                     v41_candidate_count=n, v41_suffix_components=suffix)
            if path is None:
                return d
            d.update(target_path_used=path, path_mapping=status, target_status='OK',
                     comparison_status='OK', error='', line_divergence=dv.divergence(source, target),
                     source_normalized_lines=len(dv.normalize(source)),
                     target_normalized_lines=len(dv.normalize(target)))
        else:
            status, target = dv.fetch_file(d['backport_repo'], d['backport_parent_sha'], d['target_path_used'])
            if status != 'OK':
                raise ValueError('Previously available target returned ' + status)
            if abs(dv.divergence(source, target) - float(d['line_divergence'])) > 1e-12:
                raise ValueError('Cached whole-file divergence differs from V4')
            d['v41_matching_status'] = 'EXISTING_MATCH'
        return self.context(d, source, target)


def aggregate(row, files):
    # V3 aggregation expects numeric floats, whereas V4 CSV fields are strings.
    normalized = []
    for f in files:
        f = dict(f)
        for col in ('line_divergence', 'context_line_divergence'):
            if f.get(col) not in ('', None):
                f[col] = float(f[col])
        normalized.append(f)
    result = dict(row)
    result.update(dv.summarize(normalized), **dv.summarize_context(normalized))
    result['mapped_java_files'] = sum(f['comparison_status'] == 'OK' and f['path_mapping'] != 'NONE' for f in normalized)
    for col in ('eligible_java_files', 'new_java_files_excluded', 'target_path_404_count'):
        if float(result[col]) != float(row[col]):
            raise ValueError(f'Unexpected change to invariant {col}: {key(row)}')
    result['pipeline_status'] = ('REVIEW' if result['rq2_status'] == 'INCOMPLETE' or
                                 result['context_status'] == 'INCOMPLETE' else 'COMPLETE')
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results', type=Path, default=ROOT / 'results')
    args = ap.parse_args()
    results = args.results
    if not hasattr(dv, 'context_metrics') or dv.CONTEXT_LINES != 5:
        raise ValueError('Validated V3 extract_divergence_metrics.py required')
    manifest = json.loads((results / SOURCE_FILES[2]).read_text(encoding='utf-8'))
    if digest(Path(dv.__file__)) != manifest['scripts']['extract_divergence_metrics.py']:
        raise ValueError('V3 divergence script differs from V4 manifest; restore the original version')
    paths = [results / n for n in SOURCE_FILES]
    obs, details = [pd.read_csv(p, dtype=str, keep_default_na=False).to_dict('records') for p in paths[:2]]
    if len(obs) != 474 or len({key(r) for r in obs}) != 474 or any(r['rq1_status'] != 'OK' for r in obs):
        raise ValueError('Expected complete V4 RQ1 dataset')
    if len({(*key(f), f['filename']) for f in details}) != len(details):
        raise ValueError('Duplicate file keys')
    cache = ROOT / '.api_cache'
    db_path = cache / 'v4.sqlite3'
    if not db_path.is_file():
        raise ValueError('V4 API cache not found; do not delete or move it')
    token = os.getenv('GITHUB_TOKEN', '').strip()
    if not token:
        raise ValueError('Set GITHUB_TOKEN in this terminal')
    signature = {p.name: digest(p) for p in paths}
    signature.update(refinement_sha256=digest(Path(__file__)), alignment_limit=LIMIT,
                     min_similarity=MIN_SIMILARITY, min_suffix=MIN_SUFFIX, max_candidates=MAX_CANDIDATES)
    checkpoint = cache / 'v41_repairs.json'
    saved = json.loads(checkpoint.read_text(encoding='utf-8')) if checkpoint.exists() else {'signature': signature, 'repairs': {}}
    if saved['signature'] != signature:
        raise ValueError('V4.1 inputs or implementation changed; preserve and rename v41_repairs.json before restarting refinement')
    repairs = saved['repairs']
    # Keep baseline results exactly, including all unresolved cases not selected for repair.
    todo = [i for i,f in enumerate(details) if f['comparison_status'] == 'TARGET_PATH_404' or
            (f['comparison_status'] == 'OK' and f['context_status'] == 'ERROR' and
             f['context_error'] == 'Context alignment size limit exceeded')]
    occupied = defaultdict(set)
    for i, f in enumerate(details):
        current = repairs.get(str(i), f)
        if current['comparison_status'] == 'OK':
            occupied[key(f)].add(current['target_path_used'])
    print(f'V4.1: {len(todo)} targeted file comparisons; {len(repairs)} repair checkpoints', flush=True)
    import sqlite3
    db = sqlite3.connect(db_path)
    session = CachedSession(db, token)
    dv.SESSION = session
    dv.MAX_ALIGNMENT_CELLS = LIMIT
    repair = Repair(session)
    try:
        for j,i in enumerate(todo, 1):
            if str(i) in repairs:
                continue
            f = details[i]
            new = repair.fix(f, occupied[key(f)])
            repairs[str(i)] = new
            atomic_json(checkpoint, saved)
            if new['comparison_status'] == 'OK':
                occupied[key(f)].add(new['target_path_used'])
            print(f'[{j}/{len(todo)}] {f["Project"]} {f["Backport Commit"][:8]} | {new["v41_matching_status"]} | context={new["context_status"]} | API={session.live} cache={session.hits}', flush=True)
    except (PauseExtraction, KeyboardInterrupt, requests.RequestException, dv.RateLimitError) as exc:
        print('Paused:', str(exc) or 'Interrupted', '| Restart using the same command; V4 untouched.')
        return 2
    finally:
        session.close()
        db.close()
    final_files = [repairs.get(str(i), f) for i, f in enumerate(details)]
    groups = defaultdict(list)
    for f in final_files:
        groups[key(f)].append(f)
    touched = {key(details[i]) for i in todo}
    final_obs = [aggregate(r, groups[key(r)]) if key(r) in touched else dict(r) for r in obs]
    atomic_csv(results / 'enriched_dataset_full_v41.csv', final_obs)
    atomic_csv(results / 'rq2_divergence_metrics_full_v41_files.csv', final_files)
    atomic_csv(results / 'extraction_repairs_full_v41.csv', [repairs[str(i)] for i in todo])
    atomic_json(results / 'extraction_manifest_full_v41.json', signature)
    for c in ('rq1_status', 'rq2_status', 'context_status', 'pipeline_status'):
        print(c, dict(Counter(r[c] for r in final_obs)))
    print('Remaining unresolved paths:', sum(f['comparison_status'] == 'TARGET_PATH_404' for f in final_files))
    print('Remaining context errors:', sum(f['context_status'] == 'ERROR' for f in final_files))
    print('Matching outcomes:', dict(Counter(r['v41_matching_status'] for r in repairs.values())))
    print(f'Live API requests this run: {session.live}; cache hits: {session.hits}')
    print('Saved V4.1 outputs; V4 files unchanged.')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, KeyError, OSError) as exc:
        print('ERROR:', exc, file=sys.stderr)
        sys.exit(1)
