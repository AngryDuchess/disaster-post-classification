"""Download pinned official HumAID sources. No remote Python code is executed."""
import concurrent.futures
import json
from pathlib import Path
import re
import urllib.request

from common import ROOT

ALL_REVISION = '93470f414471ae7464f4080b8a5a2b4f0f3226f5'
EVENT_REVISION = '2e7ea23332006f075068b90d401b178d847b447a'
RAW = ROOT / 'data/raw'


def download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.download')
    with urllib.request.urlopen(url, timeout=120) as response:
        with temporary.open('wb') as target:
            while chunk := response.read(1024 * 1024):
                target.write(chunk)
    temporary.replace(path)


def main():
    # Metadata is fetched at the pinned revision as well as file content.
    jobs = []
    for repo, revision, name in [
        ('QCRI/HumAID-all', ALL_REVISION, 'humaid_all_metadata.json'),
        ('QCRI/HumAID-events', EVENT_REVISION, 'humaid_events_metadata.json'),
    ]:
        target = RAW / name
        download(f'https://huggingface.co/api/datasets/{repo}/revision/{revision}', target)
        if json.loads(target.read_text())['sha'] != revision:
            raise ValueError(f'Source revision mismatch for {repo}.')
    for split, source in [('train', 'train'), ('dev', 'validation'), ('test', 'test')]:
        url = (f'https://huggingface.co/datasets/QCRI/HumAID-all/resolve/{ALL_REVISION}'
               f'/data/{source}-00000-of-00001.parquet')
        jobs.append((url, RAW / f'{split}.parquet'))
    metadata = json.loads((RAW / 'humaid_events_metadata.json').read_text())
    for entry in metadata['siblings']:
        path = entry['rfilename']
        if not re.fullmatch(r'[a-z0-9_]+/(train|dev|test)\.json', path):
            continue
        jobs.append((f'https://huggingface.co/datasets/QCRI/HumAID-events/resolve/'
                     f'{EVENT_REVISION}/{path}', RAW / 'events' / path))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(download, url, path) for url, path in jobs]
        for future in futures:
            future.result()
    print(f'Downloaded {len(jobs)} data files at pinned revisions.')


if __name__ == '__main__':
    main()
