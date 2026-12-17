#!/usr/bin/env bash
# Install the Jetson inference dependencies inside the perception image.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python3 - <<'PY'
import platform
import sys
if platform.machine() != 'aarch64' or sys.version_info[:2] != (3, 10):
    raise SystemExit('open_perception requires aarch64 and Python 3.10')
PY
TARGET=/opt/open_perception/site-packages
mkdir -p "$TARGET"
# Download only reviewed wheels, with persistent build cache and SHA256 checks.
python3 - "$ROOT/requirements.txt" <<'PYDOWNLOAD'
import hashlib
from pathlib import Path
import shlex
import subprocess
import sys
from urllib.parse import urlparse

cache = Path('/var/cache/open_perception')
cache.mkdir(parents=True, exist_ok=True)
local = []
for line in Path(sys.argv[1]).read_text().splitlines():
    if not line.strip() or line.lstrip().startswith('#'):
        continue
    name, at, url, digest = shlex.split(line)
    if at != '@' or not url.startswith('https://') or not digest.startswith('--hash=sha256:'):
        raise SystemExit(f'Invalid locked dependency: {line}')
    expected = digest.split(':', 1)[1]
    wheel = cache / Path(urlparse(url).path).name
    if not wheel.name.endswith('.whl'):
        raise SystemExit(f'Expected wheel URL: {url}')
    def valid():
        if not wheel.is_file():
            return False
        h = hashlib.sha256()
        with wheel.open('rb') as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b''):
                h.update(chunk)
        return h.hexdigest() == expected
    if not valid():
        # An aria2 control file allows an interrupted download to resume.
        if wheel.exists() and not Path(str(wheel) + '.aria2').exists():
            wheel.unlink()
        urls = [url]
        if url.startswith('https://files.pythonhosted.org/packages/'):
            urls.insert(0, url.replace('https://files.pythonhosted.org/packages/',
                                     'https://mirrors.aliyun.com/pypi/packages/', 1))
        elif url.startswith('https://github.com/ultralytics/assets/releases/download/'):
            urls.append(f'https://pypi.jetson-ai-lab.io/jp6/cu126/+f/'
                        f'{expected[:3]}/{expected[3:16]}/{wheel.name}')
        for candidate in urls:
            serial = urlparse(candidate).hostname == 'pypi.jetson-ai-lab.io'
            # This mirror serves full files only; discard partial range state.
            if serial:
                wheel.unlink(missing_ok=True)
                Path(str(wheel) + '.aria2').unlink(missing_ok=True)
            connections = '1' if serial else '8'
            result = subprocess.run([
                'aria2c', '--no-conf=true', '--user-agent=pip/22.0.2 (open_perception)',
                f'--max-connection-per-server={connections}',
                f'--split={connections}',
                '--min-split-size=1M', '--continue=true', '--auto-file-renaming=false',
                '--allow-overwrite=true', '--file-allocation=none', '--max-tries=2',
                '--retry-wait=5', '--timeout=30', '--connect-timeout=20',
                '--summary-interval=30', '--console-log-level=warn', '--show-console-readout=false',
                f'--checksum=sha-256={expected}', f'--dir={cache}', f'--out={wheel.name}', candidate,
            ], check=False)
            if result.returncode == 0 and valid():
                break
    if not valid():
        raise SystemExit(f'Cannot obtain SHA256-verified wheel: {wheel.name}')
    print(f'Verified: {wheel.name}', flush=True)
    local.append(f'{name} @ {wheel.as_uri()} {digest}')
Path('/tmp/perception-runtime/requirements-local.txt').write_text('\n'.join(local) + '\n')
PYDOWNLOAD
# ROS/OpenCV and system dependencies come from the base image and apt. Prevent
# pip dependency resolution from replacing them or selecting other GPU wheels.
python3 -m pip --isolated install --no-cache-dir --disable-pip-version-check \
    --no-index --only-binary=:all: --no-deps --require-hashes --upgrade \
    --target "$TARGET" -r /tmp/perception-runtime/requirements-local.txt
# cuDSS and CUPTI are needed when importing the Jetson PyTorch wheel. Register
# their installed library paths so torch also works with the ROS LD_LIBRARY_PATH.
find "$TARGET/nvidia" -type d -name lib | sort > /etc/ld.so.conf.d/open-perception.conf
ldconfig
PYTHONPATH="$TARGET" python3 - <<'PY'
from importlib.metadata import version
for name, expected in [('torch', '2.10.0'), ('torchvision', '0.25.0'), ('ultralytics', '8.4.121')]:
    actual = version(name)
    if actual != expected:
        raise SystemExit(f'{name}: expected {expected}, got {actual}')
    print(f'{name} {actual}')
PY
