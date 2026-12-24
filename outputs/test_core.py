"""Unit tests for core launchers, GGUF metadata inspection, download/archive safety, and build helpers.

Uses only the Python standard library so it runs anywhere without extra packages:
    python3 outputs/test_core.py
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import struct
import sys
import tarfile
import tempfile
import unittest
import urllib.error
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import llm  # noqa: E402
from outputs import build_optimal, download_model, llm_common, update_backend  # noqa: E402


def _gguf_str(text: str) -> bytes:
    raw = text.encode('utf-8')
    return struct.pack('<Q', len(raw)) + raw


def build_synthetic_gguf(path: Path, *, large_vocab_prefix: bool = False, nextn_layers: int | None = 1) -> None:
    """Write a minimal GGUF v3 header (optionally with >100 KiB tokenizer array before nextn_predict_layers)."""
    kvs: list[bytes] = []
    if large_vocab_prefix:
        # 8000 tokens * 16 bytes -> >190 KiB before architecture keys (exceeds old 64 KiB read)
        tokens = [f'token_{i:09d}' for i in range(8000)]
        arr = struct.pack('<IQ', 8, len(tokens)) + b''.join(_gguf_str(t) for t in tokens)
        kvs.append(_gguf_str('tokenizer.ggml.tokens') + struct.pack('<I', 9) + arr)
    kvs.append(_gguf_str('general.architecture') + struct.pack('<I', 8) + _gguf_str('qwen4exp'))
    if nextn_layers is not None:
        kvs.append(_gguf_str('qwen4exp.nextn_predict_layers') + struct.pack('<II', 4, nextn_layers))

    header = b'GGUF' + struct.pack('<IQQ', 3, 0, len(kvs)) + b''.join(kvs)
    path.write_bytes(header)


class _FakeHTTPResponse:
    def __init__(self, body: bytes, status: int = 200, headers: dict[str, str] | None = None):
        self._buf = io.BytesIO(body)
        self.status = status
        self.headers = headers or {}

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class GgufAndShardsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_has_embedded_mtp_small_and_zero(self):
        with_mtp = self.dir / 'with_mtp.gguf'
        no_mtp = self.dir / 'no_mtp.gguf'
        zero_mtp = self.dir / 'zero_mtp.gguf'
        build_synthetic_gguf(with_mtp, nextn_layers=1)
        build_synthetic_gguf(no_mtp, nextn_layers=None)
        build_synthetic_gguf(zero_mtp, nextn_layers=0)

        self.assertTrue(llm_common.has_embedded_mtp(with_mtp))
        self.assertFalse(llm_common.has_embedded_mtp(no_mtp))
        self.assertFalse(llm_common.has_embedded_mtp(zero_mtp))

    def test_has_embedded_mtp_past_64kib_tokenizer_array(self):
        model = self.dir / 'gsq_like.gguf'
        build_synthetic_gguf(model, large_vocab_prefix=True, nextn_layers=1)
        self.assertGreater(model.stat().st_size, 128 * 1024)
        self.assertTrue(llm_common.has_embedded_mtp(model))

    def test_has_embedded_mtp_rejects_non_gguf_and_truncated(self):
        bad = self.dir / 'bad.gguf'
        bad.write_bytes(b'NOTGGUF' + b'nextn_predict_layers' + struct.pack('<II', 4, 1))
        self.assertFalse(llm_common.has_embedded_mtp(bad))

        trunc = self.dir / 'trunc.gguf'
        trunc.write_bytes(b'GGUF' + struct.pack('<IQQ', 3, 0, 5))
        self.assertFalse(llm_common.has_embedded_mtp(trunc))

    def test_sharded_model_listing_and_missing_check(self):
        s1 = self.dir / 'Model-00001-of-00002.gguf'
        s2 = self.dir / 'Model-00002-of-00002.gguf'
        s1.write_bytes(b'1')
        self.assertEqual(llm_common.list_models(self.dir), [s1])
        self.assertEqual(llm_common.missing_shards(s1), [s2])
        s2.write_bytes(b'2')
        self.assertEqual(llm_common.list_models(self.dir), [s1])
        self.assertEqual(llm_common.missing_shards(s1), [])


class LlmLauncherTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_backend_supports_draft_vocab_chunk_boundary_and_symlinks(self):
        lib = self.dir / 'libllama-common.so.0.1'
        # Place marker right across a 1 MiB chunk boundary
        lib.write_bytes(b'x' * ((1 << 20) - 5) + b'spec-draft-vocab' + b'y' * 64)
        if not llm_common.IS_WIN:
            (self.dir / 'libllama-common.so').symlink_to(lib.name)
        self.assertTrue(llm.backend_supports_draft_vocab(self.dir))

    def test_draft_vocab_args_explicit_missing_fails(self):
        args = argparse.Namespace(draft_vocab=str(self.dir / 'missing.json'))
        with self.assertRaises(SystemExit):
            llm.draft_vocab_args(args, self.dir, Path('Qwen4-test.gguf'))

    def test_draft_vocab_args_empty_disables(self):
        args = argparse.Namespace(draft_vocab='')
        self.assertEqual(llm.draft_vocab_args(args, self.dir, Path('Qwen4-test.gguf')), [])

    def test_stop_server_refuses_on_http_503(self):
        err = urllib.error.HTTPError('http://127.0.0.1:9931/slots', 503, 'Loading', {}, io.BytesIO())
        try:
            with mock.patch.object(llm, 'http_json', side_effect=err):
                with self.assertRaises(SystemExit) as cm:
                    llm.stop_server(9931)
                self.assertIn('503', str(cm.exception))
        finally:
            err.close()

    def test_stop_server_cleans_corrupt_pid_file(self):
        with mock.patch.object(llm, 'WORK_DIR', self.dir):
            pf = llm.pid_file(9999)
            pf.write_text('not-a-pid', encoding='utf-8')
            with mock.patch.object(llm, 'http_json', side_effect=urllib.error.URLError('refused')):
                with self.assertRaises(SystemExit):
                    llm.stop_server(9999)
            self.assertFalse(pf.exists())

    def test_manage_slot_detects_flag_mismatch(self):
        model = self.dir / 'model.gguf'
        model.write_bytes(b'abc')
        st = model.stat()
        slot_dir = self.dir / 'slot-cache'
        slot_dir.mkdir()
        (slot_dir / 'test.json').write_text(json.dumps({
            'fingerprint': {
                'model_path': str(model),
                'model_bytes': st.st_size,
                'model_mtime_ns': st.st_mtime_ns,
                'shards': [{'name': model.name, 'bytes': st.st_size, 'mtime_ns': st.st_mtime_ns}],
                'build_info': 'b13171',
                'n_ctx': 163840,
                'flags': {'-ctk': 'f16', '-ctv': 'f16', '-b': '2048', '-ub': '1024',
                          '--spec-type': 'draft-mtp', '--spec-draft-n-max': '3'},
            },
        }), encoding='utf-8')

        def fake_http(url, **_kw):
            if url.endswith('/slots'):
                return [{'id': 0, 'is_processing': False}]
            if url.endswith('/props'):
                return {'model_path': str(model), 'build_info': 'b13171',
                        'default_generation_settings': {'n_ctx': 163840}}
            raise AssertionError(f'Unexpected call: {url}')

        different_flags = {'-ctk': 'f16', '-ctv': 'f16', '-b': '2048', '-ub': '1024',
                           '--spec-type': 'draft-mtp', '--spec-draft-n-max': '2'}
        with mock.patch.object(llm, 'WORK_DIR', self.dir), \
             mock.patch.object(llm, 'http_json', side_effect=fake_http), \
             mock.patch.object(llm, '_read_running_server_flags', return_value=different_flags):
            with self.assertRaises(SystemExit) as cm:
                llm.manage_slot('restore', 'test', 9931)
            self.assertIn('flags', str(cm.exception))


class DownloadModelTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def _fake_opener(self, open_fn):
        class _Opener:
            def open(self, req, timeout=60):
                return open_fn(req, timeout=timeout)
        return _Opener()

    def test_truncated_download_does_not_promote_part(self):
        def fake_open(req, timeout=60):
            if req.get_method() == 'HEAD':
                return _FakeHTTPResponse(b'', 200, {'Content-Length': '100'})
            return _FakeHTTPResponse(b'short', 200, {'Content-Length': '100'})

        with mock.patch.object(download_model, 'ROOT', self.dir), \
             mock.patch('urllib.request.build_opener', return_value=self._fake_opener(fake_open)), \
             mock.patch('urllib.request.urlopen', side_effect=fake_open):
            with self.assertRaises(SystemExit) as cm:
                download_model.download('org/repo', 'model.gguf')
            self.assertIn('Incomplete download', str(cm.exception))
        self.assertFalse((self.dir / 'models' / 'model.gguf').exists())
        self.assertTrue((self.dir / 'models' / 'model.gguf.part').is_file())

    def test_sha256_mismatch_deletes_corrupt_download(self):
        bad_sha = '0' * 64

        def fake_open(req, timeout=60):
            if req.get_method() == 'HEAD':
                return _FakeHTTPResponse(b'', 200, {'Content-Length': '5', 'X-Linked-Etag': f'"{bad_sha}"'})
            return _FakeHTTPResponse(b'hello', 200, {'Content-Length': '5', 'X-Linked-Etag': f'"{bad_sha}"'})

        with mock.patch.object(download_model, 'ROOT', self.dir), \
             mock.patch('urllib.request.build_opener', return_value=self._fake_opener(fake_open)), \
             mock.patch('urllib.request.urlopen', side_effect=fake_open):
            with self.assertRaises(SystemExit) as cm:
                download_model.download('org/repo', 'model.gguf')
            self.assertIn('SHA-256 mismatch', str(cm.exception))
        self.assertFalse((self.dir / 'models' / 'model.gguf').exists())
        self.assertFalse((self.dir / 'models' / 'model.gguf.part').exists())

    def test_complete_download_verifies_sha256_and_promotes(self):
        payload = b'valid-gguf-bytes'
        good_sha = hashlib.sha256(payload).hexdigest()

        def fake_open(req, timeout=60):
            if req.get_method() == 'HEAD':
                return _FakeHTTPResponse(b'', 200, {'Content-Length': str(len(payload)), 'X-Linked-Etag': f'"{good_sha}"'})
            return _FakeHTTPResponse(payload, 200, {'Content-Length': str(len(payload)), 'X-Linked-Etag': f'"{good_sha}"'})

        with mock.patch.object(download_model, 'ROOT', self.dir), \
             mock.patch('urllib.request.build_opener', return_value=self._fake_opener(fake_open)), \
             mock.patch('urllib.request.urlopen', side_effect=fake_open):
            download_model.download('org/repo', 'model.gguf')
        dest = self.dir / 'models' / 'model.gguf'
        self.assertEqual(dest.read_bytes(), payload)

    def test_xet_redirect_uses_x_linked_etag_not_cdn_etag(self):
        payload = b'valid-xet-gguf-bytes'
        good_sha = hashlib.sha256(payload).hexdigest()
        xet_hash = 'a' * 64
        self.assertNotEqual(good_sha, xet_hash)

        def fake_build_opener(handler):
            class _RedirectOpener:
                def open(self, req, timeout=60):
                    # Simulate HF 302 hop with X-Linked-ETag + X-Xet-Hash, then Xet CDN 200 with ETag=<xet_hash>
                    import email.message
                    redirect_headers = email.message.Message()
                    redirect_headers['X-Linked-Size'] = str(len(payload))
                    redirect_headers['X-Linked-ETag'] = f'"{good_sha}"'
                    redirect_headers['X-Xet-Hash'] = xet_hash
                    handler.redirect_request(
                        req, None, 302, 'Found', redirect_headers, 'https://cdn.example/xet-bridge/obj'
                    )
                    return _FakeHTTPResponse(b'', 200, {'Content-Length': str(len(payload)), 'ETag': f'"{xet_hash}"'})
            return _RedirectOpener()

        def fake_get(req, timeout=60):
            return _FakeHTTPResponse(payload, 200, {'Content-Length': str(len(payload)), 'ETag': f'"{xet_hash}"'})

        self.assertIsNone(download_model._parse_sha256_header({'ETag': f'"{xet_hash}"'}))
        with mock.patch.object(download_model, 'ROOT', self.dir), \
             mock.patch('urllib.request.build_opener', side_effect=fake_build_opener), \
             mock.patch('urllib.request.urlopen', side_effect=fake_get):
            download_model.download('org/repo', 'model.gguf')
        dest = self.dir / 'models' / 'model.gguf'
        self.assertEqual(dest.read_bytes(), payload)

    def test_416_rejects_unknown_remote_size(self):
        models = self.dir / 'models'
        models.mkdir()
        part = models / 'model.gguf.part'
        part.write_bytes(b'partial')

        def fake_open(req, timeout=60):
            if req.get_method() == 'HEAD':
                raise urllib.error.URLError('head failed')
            raise urllib.error.HTTPError(req.full_url, 416, 'Range Not Satisfiable', {}, io.BytesIO())

        with mock.patch.object(download_model, 'ROOT', self.dir), \
             mock.patch('urllib.request.build_opener', return_value=self._fake_opener(fake_open)), \
             mock.patch('urllib.request.urlopen', side_effect=fake_open):
            with self.assertRaises(SystemExit):
                download_model.download('org/repo', 'model.gguf')
        self.assertFalse((models / 'model.gguf').exists())

    def test_link_shard_repairs_broken_symlink(self):
        if llm_common.IS_WIN:
            self.skipTest('symlink test requires Unix symlink permissions')
        target = self.dir / 'target.gguf'
        target.write_bytes(b'shard2')
        link = self.dir / 'link.gguf'
        link.symlink_to('nonexistent.gguf')
        download_model.link_shard(link, target)
        self.assertTrue(link.is_file())
        self.assertEqual(link.read_bytes(), b'shard2')


class UpdateBackendAndBuildTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_zip_slip_blocked(self):
        zpath = self.dir / 'evil.zip'
        with zipfile.ZipFile(zpath, 'w') as z:
            z.writestr('../escape.txt', 'pwned')
        dest = self.dir / 'out'
        with self.assertRaises(ValueError):
            update_backend.extract_atomic(zpath, dest)
        self.assertFalse((self.dir / 'escape.txt').exists())

    def test_tar_slip_blocked_and_safe_tar_extracts(self):
        evil_tar = self.dir / 'evil.tar.gz'
        with tarfile.open(evil_tar, 'w:gz') as t:
            info = tarfile.TarInfo('../escape.txt')
            data = b'pwned'
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
        with self.assertRaises(Exception):
            update_backend.extract_atomic(evil_tar, self.dir / 'out_evil')
        self.assertFalse((self.dir / 'escape.txt').exists())

        good_tar = self.dir / 'good.tar.gz'
        with tarfile.open(good_tar, 'w:gz') as t:
            info = tarfile.TarInfo(f'bin/{llm_common.SERVER_BIN}')
            data = b'binary'
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
            link = tarfile.TarInfo('bin/libllama.so')
            link.type = tarfile.SYMTYPE
            link.linkname = llm_common.SERVER_BIN
            t.addfile(link)
        dest = self.dir / 'out_good'
        update_backend.extract_atomic(good_tar, dest)
        self.assertTrue((dest / 'bin' / llm_common.SERVER_BIN).is_file())

    def test_rocm_requirements_substitution(self):
        pkgs = llm_common.read_rocm_requirements('gfx1100')
        self.assertIn('rocm-sdk-device-gfx1100==10.0.0', pkgs)
        self.assertIn('rocm==10.0.0', pkgs)

    def test_build_optimal_vulkan_header_detection(self):
        vk = self.dir / 'include' / 'vulkan'
        vk.mkdir(parents=True)
        (vk / 'vulkan.h').write_text('// stub\n', encoding='utf-8')
        with mock.patch('shutil.which', return_value=None), \
             mock.patch.dict(os.environ, {'CMAKE_PREFIX_PATH': str(self.dir)}, clear=False):
            self.assertTrue(build_optimal.has_vulkan_headers())


if __name__ == '__main__':
    unittest.main(verbosity=2)
