"""Shared constants, GGUF metadata inspection, and runtime-environment helpers.

Used by llm.py, outputs/update_backend.py, outputs/build_optimal.py, and tests
so GGUF MTP detection, sharded-model discovery, NixOS Vulkan paths, and ROCm
runtime library discovery stay consistent in one place.
"""
from __future__ import annotations

import os
import re
import struct
import sys
from pathlib import Path
from typing import BinaryIO

IS_WIN = sys.platform == 'win32'
ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / 'models'
WORK_DIR = ROOT / 'work'
BACKENDS_DIR = WORK_DIR / 'backends'
CURRENT_FILE = BACKENDS_DIR / 'current.txt'
SERVER_BIN = 'llama-server.exe' if IS_WIN else 'llama-server'
DEFAULT_BACKEND = 'rocm' if IS_WIN else 'vulkan'

SHARD_RE = re.compile(r'^(?P<stem>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$', re.IGNORECASE)

# GGUF v1/v2/v3 scalar value type -> byte width
_GGUF_SCALAR_SIZES: dict[int, int] = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}
_GGUF_INT_FMTS: dict[int, str] = {
    0: '<B',
    1: '<b',
    2: '<H',
    3: '<h',
    4: '<I',
    5: '<i',
    10: '<Q',
    11: '<q',
}
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9


def current_backend_file(backend: str) -> Path:
    return CURRENT_FILE if backend == 'rocm' else BACKENDS_DIR / f'current-{backend}.txt'


def _read_exact(f: BinaryIO, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise EOFError('Unexpected EOF in GGUF header')
    return data


def _read_u(f: BinaryIO, is_v1: bool) -> int:
    fmt = '<I' if is_v1 else '<Q'
    return struct.unpack(fmt, _read_exact(f, 4 if is_v1 else 8))[0]


def _skip_gguf_value(f: BinaryIO, val_type: int, is_v1: bool, file_size: int, depth: int = 0) -> None:
    if depth > 8:
        raise ValueError('GGUF array nesting too deep')
    if val_type in _GGUF_SCALAR_SIZES:
        f.seek(_GGUF_SCALAR_SIZES[val_type], os.SEEK_CUR)
        return
    if val_type == _GGUF_TYPE_STRING:
        slen = _read_u(f, is_v1)
        if slen > file_size:
            raise ValueError('Invalid GGUF string length')
        f.seek(slen, os.SEEK_CUR)
        return
    if val_type == _GGUF_TYPE_ARRAY:
        elem_type = struct.unpack('<I', _read_exact(f, 4))[0]
        count = _read_u(f, is_v1)
        if elem_type in _GGUF_SCALAR_SIZES:
            skip = count * _GGUF_SCALAR_SIZES[elem_type]
            if skip > file_size:
                raise ValueError('Invalid GGUF array length')
            f.seek(skip, os.SEEK_CUR)
            return
        if elem_type == _GGUF_TYPE_STRING:
            len_fmt = '<I' if is_v1 else '<Q'
            len_sz = 4 if is_v1 else 8
            for _ in range(count):
                slen = struct.unpack(len_fmt, _read_exact(f, len_sz))[0]
                if slen > file_size:
                    raise ValueError('Invalid GGUF array string length')
                f.seek(slen, os.SEEK_CUR)
            return
        for _ in range(count):
            _skip_gguf_value(f, elem_type, is_v1, file_size, depth + 1)
        return
    raise ValueError(f'Unknown GGUF value type: {val_type}')


def read_gguf_int_kv(model_path: Path, key_suffix: str) -> int | None:
    """Walk the GGUF KV header cleanly (skipping large arrays) and return the first integer KV ending with key_suffix."""
    try:
        file_size = model_path.stat().st_size
        with open(model_path, 'rb') as f:
            magic = f.read(4)
            if magic != b'GGUF':
                return None
            version = struct.unpack('<I', _read_exact(f, 4))[0]
            if version not in (1, 2, 3):
                return None
            is_v1 = version == 1
            _tensor_count = _read_u(f, is_v1)
            kv_count = _read_u(f, is_v1)
            if kv_count > 100_000:
                return None
            suffix_bytes = key_suffix.encode('utf-8')
            for _ in range(kv_count):
                klen = _read_u(f, is_v1)
                if klen > 65536:
                    return None
                key = _read_exact(f, klen)
                val_type = struct.unpack('<I', _read_exact(f, 4))[0]
                if key.endswith(suffix_bytes) and val_type in _GGUF_INT_FMTS:
                    fmt = _GGUF_INT_FMTS[val_type]
                    return struct.unpack(fmt, _read_exact(f, _GGUF_SCALAR_SIZES[val_type]))[0]
                _skip_gguf_value(f, val_type, is_v1, file_size)
                if f.tell() > file_size:
                    return None
    except (OSError, EOFError, struct.error, ValueError):
        return None
    return None


def has_embedded_mtp(model_path: Path) -> bool:
    """Detect non-zero *.nextn_predict_layers anywhere in the GGUF KV metadata header."""
    val = read_gguf_int_kv(Path(model_path), '.nextn_predict_layers')
    return bool(val and val > 0)


def model_shards(model_path: Path) -> list[Path]:
    """Return all expected shard paths for a sharded GGUF, or [model_path] for a single file."""
    m = SHARD_RE.match(model_path.name)
    if not m:
        return [model_path]
    total = int(m.group('total'))
    if total < 1 or total > 99999:
        return [model_path]
    stem = m.group('stem')
    return [model_path.with_name(f'{stem}-{i:05d}-of-{total:05d}.gguf') for i in range(1, total + 1)]


def missing_shards(model_path: Path) -> list[Path]:
    """Return any missing shard files for a model path."""
    return [p for p in model_shards(model_path) if not p.is_file()]


def list_models(models_dir: Path = MODELS_DIR) -> list[Path]:
    """List logical GGUF models in models_dir, collapsing multi-shard sets to shard 1."""
    if not models_dir.is_dir():
        return []
    result: list[Path] = []
    for p in sorted(models_dir.glob('*.gguf')):
        m = SHARD_RE.match(p.name)
        if m and int(m.group('idx')) != 1:
            continue
        result.append(p)
    return result


def find_nixos_vulkan_lib_dirs() -> list[Path]:
    """Locate libvulkan.so.1 and Mesa ICD libs on NixOS so libggml-vulkan.so loads cleanly."""
    if IS_WIN:
        return []
    dirs: list[Path] = []
    nix_store = Path('/nix/store')
    if nix_store.is_dir():
        loaders = [d for d in nix_store.glob('*-vulkan-loader-*/lib') if (d / 'libvulkan.so.1').is_file()]

        def ver_key(p: Path) -> tuple[int, ...]:
            ver = p.parent.name.split('-vulkan-loader-', 1)[-1]
            return tuple(int(x) for x in re.findall(r'\d+', ver))

        if loaders:
            dirs.append(max(loaders, key=ver_key))
    opengl = Path('/run/opengl-driver/lib')
    if opengl.is_dir():
        dirs.append(opengl)
    return dirs


def rocm_expected_lib_dirs() -> list[Path]:
    """Return the expected ROCm runtime library directories inside work/rocm10-runtime."""
    venv = WORK_DIR / 'rocm10-runtime'
    if IS_WIN:
        site = venv / 'Lib' / 'site-packages'
        return [site / '_rocm_sdk_core' / 'bin', site / '_rocm_sdk_libraries' / 'bin']
    sites = sorted((venv / 'lib').glob('python*/site-packages')) if (venv / 'lib').is_dir() else []
    if not sites:
        return []
    site = sites[0]
    return [site / '_rocm_sdk_core' / 'lib', site / '_rocm_sdk_libraries' / 'lib']


def rocm_runtime_ready() -> bool:
    """True when both expected ROCm SDK library directories exist."""
    dirs = rocm_expected_lib_dirs()
    return len(dirs) == 2 and all(d.is_dir() for d in dirs)


def read_rocm_requirements(gfx: str = 'gfx1152') -> list[str]:
    """Read pinned ROCm wheel specs from outputs/rocm-runtime-requirements.txt, substituting GPU target."""
    req_file = ROOT / 'outputs' / 'rocm-runtime-requirements.txt'
    pkgs: list[str] = []
    for raw in req_file.read_text(encoding='utf-8').splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('rocm-sdk-device-'):
            line = re.sub(r'^rocm-sdk-device-[^=<>!~]+', f'rocm-sdk-device-{gfx}', line)
        pkgs.append(line)
    return pkgs


def build_runtime_env(backend: str = 'rocm', exe_dir: Path | None = None) -> dict[str, str]:
    """Prepend backend runtime libraries (ROCm venv or NixOS Vulkan loader) and exe_dir on Linux."""
    env = os.environ.copy()
    if backend == 'vulkan':
        lib_dirs = ([exe_dir] if exe_dir and not IS_WIN else []) + find_nixos_vulkan_lib_dirs()
        var = 'PATH' if IS_WIN else 'LD_LIBRARY_PATH'
    else:
        rocm_dirs = rocm_expected_lib_dirs()
        if IS_WIN:
            lib_dirs = rocm_dirs
            var = 'PATH'
        else:
            lib_dirs = ([exe_dir] if exe_dir else []) + rocm_dirs
            var = 'LD_LIBRARY_PATH'
    existing = [str(d) for d in lib_dirs if d.is_dir()]
    if existing:
        env[var] = os.pathsep.join(existing + ([env[var]] if env.get(var) else []))
    return env
