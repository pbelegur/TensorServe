"""NVML collection test with synthetic GPU readings, not hardware measurements."""
from types import SimpleNamespace
from prometheus_client import CollectorRegistry, generate_latest
from observability.gpu_exporter.exporter import GPUCollector

def test_exporter_synthetic():
    class Fake:
        NVMLError = RuntimeError
        NVML_TEMPERATURE_GPU = 0
        NVML_CLOCK_GRAPHICS = 0
        def nvmlInit(self): pass
        def nvmlShutdown(self): pass
        def nvmlDeviceGetCount(self): return 1
        def nvmlDeviceGetHandleByIndex(self, i): return i
        def nvmlDeviceGetMemoryInfo(self, h): return SimpleNamespace(total=100, used=40, free=60)
        def nvmlDeviceGetUtilizationRates(self, h): return SimpleNamespace(gpu=25, memory=10)
        def nvmlDeviceGetTemperature(self, h, t): return 55
        def nvmlDeviceGetPowerUsage(self, h): raise RuntimeError('unsupported')
        def nvmlDeviceGetClockInfo(self, h, t): return 1000
    reg = CollectorRegistry(); reg.register(GPUCollector(Fake()))
    result = generate_latest(reg).decode()
    assert 'docinfer_gpu_memory_used_bytes{gpu="0"} 40.0' in result
    assert 'docinfer_gpu_utilization_ratio{gpu="0"} 0.25' in result
    assert 'docinfer_gpu_power_watts{gpu=' not in result
