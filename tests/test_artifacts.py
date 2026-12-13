import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from src.utils.artifacts import download_archive, download_weights


class Response(io.BytesIO):
    status = 200
    headers = {}


class ArtifactTests(unittest.TestCase):
    def test_download_install_and_repair_from_verified_cache(self):
        value = b'checkpoint'
        member = 'outputs/model/best.pt'
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, 'w') as archive:
            archive.writestr(member, value)
        content = stream.getvalue()
        manifest = dict(version='v1', base_url='https://example.com', archives=[dict(
            name='model.zip', size=len(content), sha256=hashlib.sha256(content).hexdigest(),
            files=[dict(path=member, size=len(value), sha256=hashlib.sha256(value).hexdigest())])])
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'weights.json'
            path.write_text(json.dumps(manifest), encoding='utf-8')
            with patch('urllib.request.urlopen', return_value=Response(content)) as request:
                download_weights(path, root)
                request.assert_called_once()
            target = root / member
            self.assertEqual(target.read_bytes(), value)
            with patch('urllib.request.urlopen', side_effect=AssertionError('Unexpected network request')):
                download_weights(path, root)
                target.write_bytes(b'corrupted')
                download_weights(path, root)
            self.assertEqual(target.read_bytes(), value)

    def test_path_outside_outputs_is_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / 'weights.json'
            manifest.write_text(json.dumps(dict(version='v1', archives=[dict(
                name='bad.zip', files=[dict(path='outputs/../../outside.pt')])])), encoding='utf-8')
            with patch('urllib.request.urlopen', side_effect=AssertionError('Unexpected network request')):
                with self.assertRaises(ValueError):
                    download_weights(manifest, root)

    def test_bad_checksum_does_not_install_archive(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'model.zip'
            with patch('urllib.request.urlopen', side_effect=lambda *a, **k: Response(b'bad')), \
                 patch('time.sleep'):
                with self.assertRaisesRegex(ValueError, 'checksum'):
                    download_archive('https://example.com/model.zip', path, dict(size=3, sha256='wrong'))
            self.assertFalse(path.exists())

    def test_partial_download_resumes(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'model.zip'
            path.with_suffix('.zip.part').write_bytes(b'abc')
            response = Response(b'def')
            response.status = 206
            response.headers = {'Content-Range': 'bytes 3-5/6'}
            with patch('urllib.request.urlopen', return_value=response) as request:
                download_archive('https://example.com/model.zip', path,
                                 dict(size=6, sha256=hashlib.sha256(b'abcdef').hexdigest()))
            self.assertEqual(request.call_args.args[0].get_header('Range'), 'bytes=3-')
            self.assertEqual(path.read_bytes(), b'abcdef')


if __name__ == '__main__':
    unittest.main()
