import os
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(shutil.which('nvidia-smi') is None, reason='NVIDIA tooling unavailable')

def test_cuda_kernels_and_torch():
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    binary = os.getenv('DOCINFER_CUDA_BINARY')
    if not binary or not Path(binary).is_file(): pytest.skip('set DOCINFER_CUDA_BINARY to built matmul executable')
    subprocess.run([binary, '37', '53', '29', '--tile', '8', '--warmup', '1', '--iterations', '1'], check=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    a = ((torch.arange(37*29, dtype=torch.float32).reshape(37,29) % 13)-6)/13
    b = ((torch.arange(29*53, dtype=torch.float32).reshape(29,53) % 11)-5)/11
    gpu = (a.cuda() @ b.cuda()).cpu()
    assert torch.allclose(gpu, a @ b, atol=1e-3, rtol=1e-4)
