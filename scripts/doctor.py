import importlib.util
import json
import platform
import shutil
import subprocess
import sys

def command(name, *args):
    if not shutil.which(name): return 'not found'
    try:
        r = subprocess.run([name, *args], capture_output=True, text=True, timeout=10)
        return {'exit_code': r.returncode, 'output': (r.stdout + r.stderr).strip()}
    except (OSError, subprocess.TimeoutExpired) as e: return str(e)

print(json.dumps({'os': platform.platform(), 'python': sys.version, 'nvidia_smi': command('nvidia-smi'), 'nvcc': command('nvcc', '--version'), 'docker_client': command('docker', '--version'), 'docker_daemon': command('docker', 'info', '--format', '{{.ServerVersion}}'), 'torch_installed': bool(importlib.util.find_spec('torch'))}, indent=2))
