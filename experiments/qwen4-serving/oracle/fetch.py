from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import re
import subprocess
import sys

if len(sys.argv) not in (2, 3):
    sys.exit('usage: fetch.py MODEL_JSON [FIRST_SHARD]')
source = json.loads(Path(sys.argv[1]).read_bytes())['source']
repo, rev = source['repository'], source['revision']
hashes = source['sha256']
if not re.fullmatch(r'[\w.-]+/[\w.-]+', repo) or not re.fullmatch('[a-fA-F0-9]{40}', rev):
    sys.exit('expected a model repository and full revision')
if not isinstance(hashes, list) or len(hashes) != 2 or not all(re.fullmatch('[a-fA-F0-9]{64}', h) for h in hashes):
    sys.exit('expected two shard SHA-256 hashes')

if len(sys.argv) == 3:
    first = sys.argv[2]
    suffix = '-00001-of-00002.gguf'
    if not first.endswith(suffix):
        sys.exit('expected first shard ending in ' + suffix)
    for path, expected in zip([first, first[:-len(suffix)] + '-00002-of-00002.gguf'], hashes):
        with open(path, 'rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != expected.lower():
                sys.exit('wrong shard: ' + path)
    sys.exit(0)

files, lengths, ranges = source['files'], source['lengths'], source['ranges']
if not all(isinstance(v, list) and len(v) == 2 for v in (files, lengths, ranges)):
    sys.exit('expected two shards')
for name, length, spans in zip(files, lengths, ranges):
    if not re.fullmatch(r'[\w./-]+', name) or '..' in name.split('/') or type(length) is not int:
        sys.exit('invalid shard metadata')
    if not spans or not all(type(a) is type(b) is int and 0 <= a < b <= length for a, b in spans):
        sys.exit('invalid byte ranges')

work = Path('.work')
work.mkdir(exist_ok=True)


def fetch(span):
    start, end = span
    part = work / f'part-{start}'
    headers = subprocess.check_output([
        'curl', '-fsSL', '--retry', '4', '-D', '-', '-r', f'{start}-{end-1}',
        '-o', part, f'https://huggingface.co/{repo}/resolve/{rev}/{name}',
    ]).decode().lower().splitlines()
    if f'content-range: bytes {start}-{end-1}/{length}' not in headers or part.stat().st_size != end-start:
        raise ValueError(span)
    with path.open('r+b') as out:
        out.seek(start)
        out.write(part.read_bytes())
    part.unlink()


chunk = 32 << 20
for shard, (name, length, spans) in enumerate(zip(files, lengths, ranges), 1):
    path = work / f'model-{shard:05}-of-00002.gguf'
    with path.open('wb') as out:
        out.truncate(length)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, ((p, min(p+chunk, b)) for a, b in spans for p in range(a, b, chunk))))
    print(path, flush=True)
