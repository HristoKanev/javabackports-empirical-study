"""V4 orchestration for the validated JavaBackports V3 extraction scripts.
Run from the repository root: python run_full_extraction.py --pilot
Then: python run_full_extraction.py
Only public historical GitHub GET requests are made. Keep .api_cache/ private.
"""
import argparse
import contextlib
import hashlib
import importlib.metadata
import io
import json
import os
import sqlite3
import sys
import tempfile
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import requests
import commit_verification as cv
import extract_patch_metrics as pm
import extract_divergence_metrics as dv

ROOT = Path(__file__).resolve().parent
KEYS = ['Project', 'Original Version', 'Original Commit', 'Backport Version', 'Backport Commit', 'Backport Date', 'Type']
SOURCE_KEYS = ['original_repo', 'Original Commit', 'original_parent_sha', 'filename']
FILE_COLS = SOURCE_KEYS + ['previous_filename', 'status', 'additions', 'deletions']


class PauseExtraction(Exception):
    """Bypass legacy per-file error handlers for run-wide transient issues."""


def utc(ts):
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec='seconds')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def init_db(path):
    db = sqlite3.connect(path)
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA synchronous=FULL')
    db.executescript('''
    CREATE TABLE IF NOT EXISTS http_cache (url TEXT PRIMARY KEY, headers TEXT NOT NULL, body BLOB NOT NULL);
    CREATE TABLE IF NOT EXISTS checkpoints (run TEXT NOT NULL, row_id INTEGER NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(run,row_id));
    CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
    ''')
    db.commit()
    return db


class CachedSession(requests.Session):
    def __init__(self, db, token):
        super().__init__()
        self.db = db
        self.headers.update({'Accept': 'application/vnd.github+json', 'Authorization': 'Bearer ' + token})
        self.hits = self.live = 0
        self.remaining = '?'

    def get(self, url, **kwargs):
        prepared = requests.Request('GET', url, params=kwargs.get('params')).prepare()
        key = prepared.url
        parsed = urlsplit(key)
        if parsed.scheme != 'https' or parsed.netloc != 'api.github.com':
            raise PauseExtraction('Refusing unexpected API host')
        cacheable = parsed.path.startswith('/repos/')
        if cacheable:
            hit = self.db.execute('SELECT headers,body FROM http_cache WHERE url=?', (key,)).fetchone()
            if hit:
                self.hits += 1
                r = requests.Response()
                r.status_code = 200
                r.url = key
                r.headers.update(json.loads(hit[0]))
                r._content = zlib.decompress(hit[1])
                r.encoding = 'utf-8'
                return r
        blocked = self.db.execute("SELECT value FROM meta WHERE key='blocked_until'").fetchone()
        if blocked and float(blocked[0]) > time.time():
            raise PauseExtraction('Rate-limit cooldown active; retry after ' + utc(float(blocked[0])))
        kwargs.setdefault('timeout', (15, 60))
        for attempt in range(3):
            self.live += 1
            try:
                r = super().get(url, **kwargs)
            except requests.RequestException as exc:
                if attempt == 2:
                    raise PauseExtraction(f'Network error after 3 attempts: {type(exc).__name__}') from None
                time.sleep(2 ** attempt)
                continue
            self.remaining = r.headers.get('X-RateLimit-Remaining', self.remaining)
            limited = r.status_code == 429 or (r.status_code == 403 and (
                self.remaining == '0' or 'rate limit' in r.text.lower() or 'Retry-After' in r.headers))
            if limited:
                now = time.time()
                until = now + 60
                try:
                    until = max(until, now + int(r.headers.get('Retry-After', '0')))
                    if self.remaining == '0':
                        until = max(until, int(r.headers.get('X-RateLimit-Reset', '0')) + 2)
                except ValueError:
                    pass
                with self.db:
                    self.db.execute("INSERT OR REPLACE INTO meta VALUES ('blocked_until',?)", (str(until),))
                raise PauseExtraction('GitHub rate limit; retry after ' + utc(until))
            if r.status_code in (401, 403):
                raise PauseExtraction(f'GitHub HTTP {r.status_code}; check token/access before restarting')
            if r.status_code >= 500 or r.status_code == 408:
                if attempt == 2:
                    raise PauseExtraction(f'GitHub HTTP {r.status_code} after 3 attempts')
                time.sleep(2 ** attempt)
                continue
            if cacheable and r.status_code == 200:
                # Store only valid JSON responses and headers needed by the extractors.
                try:
                    r.json()
                except ValueError:
                    raise PauseExtraction('GitHub returned invalid JSON; restart later') from None
                headers = {k: v for k, v in r.headers.items() if k.lower() in ('link', 'content-type')}
                with self.db:
                    self.db.execute('INSERT OR REPLACE INTO http_cache VALUES (?,?,?)',
                                    (key, json.dumps(headers), zlib.compress(r.content)))
            if self.remaining == '0' and r.headers.get('X-RateLimit-Reset', '').isdigit():
                until = int(r.headers['X-RateLimit-Reset']) + 2
                with self.db:
                    self.db.execute("INSERT OR REPLACE INTO meta VALUES ('blocked_until',?)", (str(until),))
            return r
        raise AssertionError('unreachable')


def load_dataset(path, pilot):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.columns = df.columns.str.strip()
    if set(KEYS) - set(df.columns):
        raise ValueError(f'Missing dataset columns: {set(KEYS) - set(df.columns)}')
    for col in KEYS:
        df[col] = df[col].str.strip()
    if len(df) != 474 or (df[KEYS] == '').any().any() or df.duplicated(KEYS).any():
        raise ValueError('Expected exactly 474 distinct, non-empty JavaBackports observations')
    if set(df.Project) != set(cv.TARGET_REPOS):
        raise ValueError('Unexpected project set')
    for col in ('Original Commit', 'Backport Commit'):
        if not df[col].str.fullmatch(r'[0-9a-fA-F]{40}').all():
            raise ValueError(f'Invalid SHA in {col}')
    if not df.Type.isin(['TYPE-I', 'TYPE-II', 'TYPE-III', 'TYPE-IV', 'TYPE-V']).all():
        raise ValueError('Unexpected adaptation category')
    if df.duplicated(['Project', 'Original Commit', 'Backport Commit']).any():
        raise ValueError('Duplicate observation key')
    if pilot:
        df = df.groupby('Project', sort=True).head(1)
    return df.to_dict('records')


def verify_row(row):
    project = row['Project']
    target = cv.TARGET_REPOS[project]
    if project.startswith('jdk'):
        if row['Original Version'] != 'jdk':
            raise ValueError('Unexpected OpenJDK source version')
        orig = ['openjdk/jdk']
        release = target.removesuffix('-dev')
        targets = [target, release]
        if row['Backport Version'] == release.split('/')[-1]:
            targets.reverse()
    else:
        orig = targets = [target]
    results = [cv.verify(orig, row['Original Commit']), cv.verify(targets, row['Backport Commit'])]
    record = dict(row)
    for prefix, res in zip(('original', 'backport'), results):
        record.update({f'{prefix}_{k}': v for k, v in res.items()})
    record['all_four_verified'] = all(r[k] == 'OK' for r in results for k in ('commit_status', 'parent_status'))
    return record


def extract_row(row, work):
    verified = verify_row(row)
    rq1 = dict(verified, rq1_status='NOT_VERIFIED', rq1_error='')
    files = []
    if verified['original_commit_status'] == verified['original_parent_status'] == 'OK':
        key = (verified['original_repo'], row['Original Commit'], verified['original_parent_sha'])
        try:
            data, entries = pm.fetch_commit(*key)
            rq1.update(pm.calculate_metrics(data, entries), rq1_status='OK')
            files = [dict(zip(SOURCE_KEYS[:3], key), filename=f['filename'], previous_filename=f.get('previous_filename', ''),
                          status=f['status'], additions=f['additions'], deletions=f['deletions']) for f in entries]
            # Test composition is an RQ1 property and does not require target availability.
            rq1.update(dv.test_metrics(files))
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            rq1.update(rq1_status='ERROR', rq1_error=str(exc))
    rq2 = dict(rq1, rq2_status='NOT_VERIFIED', rq2_error='', context_status='NOT_ATTEMPTED')
    details = []
    if rq1['rq1_status'] == 'OK' and verified['all_four_verified']:
        if not files:
            # An empty diff has no eligible Java files, not a missing file list.
            rq2.update(dv.summarize([]), **dv.summarize_context([]))
        else:
            # Call the exact validated V3 implementation, with one observation at a time.
            inp, fl, out = (work / name for name in ('input.csv', 'files.csv', 'output.csv'))
            pd.DataFrame([rq1]).to_csv(inp, index=False)
            pd.DataFrame(files, columns=FILE_COLS).to_csv(fl, index=False)
            with contextlib.redirect_stdout(io.StringIO()):
                dv.run(inp, fl, out)
            rq2 = pd.read_csv(out, dtype=str, keep_default_na=False).iloc[0].to_dict()
            try:
                details = pd.read_csv(out.with_name('output_files.csv'), dtype=str, keep_default_na=False).to_dict('records')
            except pd.errors.EmptyDataError:
                details = []
            if len(details) != rq1['java_files_changed']:
                raise ValueError('V3 file-detail count differs from RQ1 Java file count')
            if rq2['rq2_status'] == 'RATE_LIMIT' or rq2['context_status'] == 'RATE_LIMIT':
                raise PauseExtraction('V3 reported rate limit')
    return {'verification': verified, 'rq1': rq1, 'rq1_files': files, 'rq2': rq2, 'rq2_files': details}


def complete(payload):
    r = payload['rq2']
    return (payload['verification']['all_four_verified'] and r['rq1_status'] == 'OK' and
            r['rq2_status'] in ('OK', 'NO_ELIGIBLE_FILES', 'NO_COMPARABLE_FILES') and
            r['context_status'] in ('OK', 'NO_ELIGIBLE_FILES', 'NO_COMPARABLE_CONTEXT'))


def atomic_csv(records, path, required=()):
    frame = pd.DataFrame(records)
    frame = frame.reindex(columns=list(dict.fromkeys([*required, *frame.columns])))
    tmp = path.with_suffix('.csv.tmp')
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def export(rows, saved, out, suffix):
    ver, rq1, rq2, details, unique_files = [], [], [], [], {}
    for i, row in enumerate(rows):
        p = saved.get(i)
        if p is None:
            v = dict(row, all_four_verified=False, original_commit_status='NOT_ATTEMPTED', backport_commit_status='NOT_ATTEMPTED')
            a = dict(v, rq1_status='NOT_ATTEMPTED')
            b = dict(a, rq2_status='NOT_ATTEMPTED', context_status='NOT_ATTEMPTED', pipeline_status='PENDING')
        else:
            v, a, b = p['verification'], p['rq1'], dict(p['rq2'])
            b['pipeline_status'] = 'COMPLETE' if complete(p) else 'REVIEW'
            for f in p['rq1_files']:
                key = tuple(f[k] for k in SOURCE_KEYS)
                if key in unique_files and unique_files[key] != f:
                    raise ValueError('Inconsistent repeated original file metadata')
                unique_files[key] = f
            details.extend(p['rq2_files'])
        ver.append(v); rq1.append(a); rq2.append(b)
    out.mkdir(parents=True, exist_ok=True)
    atomic_csv(ver, out / f'commit_verification_{suffix}.csv', KEYS)
    atomic_csv(rq1, out / f'rq1_patch_metrics_{suffix}.csv', KEYS)
    atomic_csv(list(unique_files.values()), out / f'rq1_patch_metrics_{suffix}_files.csv', FILE_COLS)
    atomic_csv(rq2, out / f'rq2_divergence_metrics_{suffix}.csv', KEYS)
    atomic_csv(details, out / f'rq2_divergence_metrics_{suffix}_files.csv', ['Project', 'Original Commit', 'Backport Commit', 'filename'])
    atomic_csv(rq2, out / f'enriched_dataset_{suffix}.csv', KEYS)
    atomic_csv([r for r in rq2 if r['pipeline_status'] != 'COMPLETE'], out / f'extraction_review_{suffix}.csv', KEYS + ['pipeline_status'])
    print(f'\nSaved {len(rows)} observation rows to results ({suffix}).')
    for col in ('pipeline_status', 'rq1_status', 'rq2_status', 'context_status'):
        print(col + ': ' + str(pd.DataFrame(rq2)[col].value_counts().to_dict()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot', action='store_true', help='one observation per repository; isolated V4 outputs')
    p.add_argument('--export-only', action='store_true', help='export existing checkpoints without API requests')
    p.add_argument('--skip-review', action='store_true', help='do not reattempt rows previously marked REVIEW')
    p.add_argument('--input', type=Path, default=ROOT / 'dataset' / 'all_projects_combined.csv')
    args = p.parse_args()
    if not hasattr(dv, 'context_metrics') or not hasattr(dv, 'test_metrics') or dv.CONTEXT_LINES != 5:
        p.error('Install the validated V3 code as extract_divergence_metrics.py first')
    rows = load_dataset(args.input, args.pilot)
    suffix = 'pilot_v4' if args.pilot else 'full_v4'
    cache = ROOT / '.api_cache'
    cache.mkdir(exist_ok=True)
    manifest = {'dataset_sha256': digest(args.input), 'mode': suffix, 'observations': len(rows),
                'scripts': {Path(m.__file__).name: digest(Path(m.__file__)) for m in (cv, pm, dv)},
                'orchestrator_sha256': digest(Path(__file__)), 'python': sys.version.split()[0],
                'dependencies': {x: importlib.metadata.version(x) for x in ('pandas','requests','rapidfuzz')}}
    signature = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    db = init_db(cache / 'v4.sqlite3')
    out = ROOT / 'results'
    out.mkdir(exist_ok=True)
    manifest_path = out / f'extraction_manifest_{suffix}.json'
    try:
        old = db.execute('SELECT value FROM meta WHERE key=?', ('run_'+suffix,)).fetchone()
        if old and old[0] != signature:
            raise ValueError('Dataset, scripts or dependencies changed since checkpoint. Preserve old outputs and move .api_cache to a backup before starting a new run.')
        with db:
            db.execute('INSERT OR REPLACE INTO meta VALUES (?,?)', ('run_'+suffix, signature))
        saved = {i: json.loads(payload) for i, payload in db.execute('SELECT row_id,payload FROM checkpoints WHERE run=?', (signature,))}
        manifest_path.write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
        print(f'{suffix}: {len(rows)} observations; {len(saved)} existing checkpoints')
        if args.export_only:
            export(rows, saved, out, suffix)
            return 0
        token = os.getenv('GITHUB_TOKEN', '').strip()
        if not token:
            raise ValueError('Set GITHUB_TOKEN in this PowerShell terminal before running')
        session = CachedSession(db, token)
        cv.SESSION = pm.SESSION = dv.SESSION = session
        cv.get_commit.cache_clear()
        code = 0
        try:
            if any(i not in saved or (not args.skip_review and not complete(saved[i])) for i in range(len(rows))):
                rate = session.get('https://api.github.com/rate_limit', timeout=(15, 30))
                rate.raise_for_status()
                core = rate.json()['resources']['core']
                print(f"GitHub core allowance: {core['remaining']}/{core['limit']}")
                if core['limit'] <= 60:
                    raise PauseExtraction('Authenticated API allowance not confirmed')
                if core['remaining'] == 0:
                    with db:
                        db.execute("INSERT OR REPLACE INTO meta VALUES ('blocked_until',?)", (str(core['reset'] + 2),))
                    print('Core allowance exhausted; cached requests only until ' + utc(core['reset'] + 2))
            with tempfile.TemporaryDirectory(prefix='javabackports_v4_') as temp:
                for i, row in enumerate(rows):
                    if i in saved and (complete(saved[i]) or args.skip_review):
                        continue
                    payload = extract_row(row, Path(temp))
                    with db:
                        db.execute('INSERT OR REPLACE INTO checkpoints VALUES (?,?,?)',
                                   (signature, i, json.dumps(payload, allow_nan=False)))
                    saved[i] = payload
                    r = payload['rq2']
                    print(f"[{i+1}/{len(rows)}] {row['Project']} | {row['Backport Commit'][:8]} | RQ1={r['rq1_status']} RQ2={r['rq2_status']} context={r['context_status']} | API={session.live} cache={session.hits} remaining={session.remaining}", flush=True)
        except (PauseExtraction, KeyboardInterrupt) as exc:
            print('\nPaused:', str(exc) or 'Interrupted by user')
            code = 2
        finally:
            session.close()
            export(rows, saved, out, suffix)
            print(f'Live API requests this run: {session.live}; persistent cache hits: {session.hits}')
        return code
    finally:
        db.close()


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, requests.RequestException) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
