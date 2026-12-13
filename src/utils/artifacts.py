import hashlib
import json
from pathlib import Path
import shutil
import time
import urllib.request
import zipfile


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def destination(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root / 'outputs'):
        raise ValueError(f'Artifact path must stay inside outputs/: {name}')
    return path


def download_archive(url, path, expected):
    partial = path.with_suffix(path.suffix + '.part')
    for attempt in range(3):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset >= expected['size']:
            if offset == expected['size'] and sha256(partial) == expected['sha256']:
                partial.replace(path)
                return
            partial.unlink()
            offset = 0
        request = urllib.request.Request(url, headers={'User-Agent': 'buyer-price-extraction'})
        if offset:
            request.add_header('Range', f'bytes={offset}-')
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                resumed = offset and response.status == 206
                if resumed and not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                    raise ValueError('Unexpected download range.')
                total = offset if resumed else 0
                last_report = time.monotonic()
                with partial.open('ab' if resumed else 'wb') as stream:
                    while chunk := response.read(8 * 1024 * 1024):
                        stream.write(chunk)
                        total += len(chunk)
                        if time.monotonic() - last_report >= 15:
                            print(f'{path.name}: {total / expected["size"]:.0%}', flush=True)
                            last_report = time.monotonic()
            if partial.stat().st_size != expected['size'] or sha256(partial) != expected['sha256']:
                raise ValueError(f'Archive checksum mismatch: {path.name}')
            partial.replace(path)
            return
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2)


def download_weights(manifest_path, root=None):
    root = Path(root or Path.cwd()).resolve()
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    cache = root / '.cache' / 'artifacts' / manifest['version']
    cache.mkdir(parents=True, exist_ok=True)
    for archive in manifest['archives']:
        targets = {entry['path']: destination(root, entry['path']) for entry in archive['files']}
        valid = lambda entry: targets[entry['path']].is_file() and sha256(targets[entry['path']]) == entry['sha256']
        if all(valid(entry) for entry in archive['files']):
            print(f'{archive["name"]}: installed and verified', flush=True)
            continue
        path = cache / archive['name']
        if not path.is_file() or sha256(path) != archive['sha256']:
            download_archive(f'{manifest["base_url"]}/{archive["name"]}', path, archive)
        with zipfile.ZipFile(path) as source:
            if len(source.namelist()) != len(targets) or set(source.namelist()) != set(targets):
                raise ValueError('Archive members do not match the manifest.')
            for entry in archive['files']:
                target = targets[entry['path']]
                if source.getinfo(entry['path']).file_size != entry['size']:
                    raise ValueError('Unexpected artifact size.')
                if valid(entry):
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                partial = target.with_name(target.name + '.download')
                with source.open(entry['path']) as stream, partial.open('wb') as output:
                    shutil.copyfileobj(stream, output, length=8 * 1024 * 1024)
                if sha256(partial) != entry['sha256']:
                    raise ValueError(f'Artifact checksum mismatch: {entry["path"]}')
                partial.replace(target)
        print(f'{archive["name"]}: installed and verified', flush=True)
