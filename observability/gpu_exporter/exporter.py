"""NVML custom collector; unavailable readings are omitted rather than invented."""
import os
from prometheus_client import start_http_server
from prometheus_client.core import GaugeMetricFamily, REGISTRY

class GPUCollector:
    def __init__(self, nvml): self.nvml = nvml
    def collect(self):
        nv = self.nvml
        up = GaugeMetricFamily('docinfer_gpu_exporter_up', 'NVML collection succeeded')
        metrics = {
            'memory_total_bytes': GaugeMetricFamily('docinfer_gpu_memory_total_bytes', 'Total VRAM bytes', labels=['gpu']),
            'memory_used_bytes': GaugeMetricFamily('docinfer_gpu_memory_used_bytes', 'Used VRAM bytes', labels=['gpu']),
            'memory_free_bytes': GaugeMetricFamily('docinfer_gpu_memory_free_bytes', 'Free VRAM bytes', labels=['gpu']),
            'utilization_ratio': GaugeMetricFamily('docinfer_gpu_utilization_ratio', 'Fraction of time GPU was busy', labels=['gpu']),
            'memory_utilization_ratio': GaugeMetricFamily('docinfer_gpu_memory_utilization_ratio', 'Fraction of time device memory was active', labels=['gpu']),
            'temperature_celsius': GaugeMetricFamily('docinfer_gpu_temperature_celsius', 'GPU temperature in degrees Celsius', labels=['gpu']),
            'power_watts': GaugeMetricFamily('docinfer_gpu_power_watts', 'GPU power draw in watts', labels=['gpu']),
            'clock_hertz': GaugeMetricFamily('docinfer_gpu_clock_hertz', 'GPU graphics clock in hertz', labels=['gpu']),
        }
        initialized = False
        try:
            nv.nvmlInit(); initialized = True
            for i in range(nv.nvmlDeviceGetCount()):
                handle = nv.nvmlDeviceGetHandleByIndex(i); label = [str(i)]
                try:
                    mem = nv.nvmlDeviceGetMemoryInfo(handle)
                    for suffix in ('total', 'used', 'free'): metrics['memory_'+suffix+'_bytes'].add_metric(label, getattr(mem, suffix))
                except nv.NVMLError: pass
                try:
                    util = nv.nvmlDeviceGetUtilizationRates(handle)
                    metrics['utilization_ratio'].add_metric(label, util.gpu/100)
                    metrics['memory_utilization_ratio'].add_metric(label, util.memory/100)
                except nv.NVMLError: pass
                for key, call, scale in [('temperature_celsius', lambda: nv.nvmlDeviceGetTemperature(handle, nv.NVML_TEMPERATURE_GPU), 1), ('power_watts', lambda: nv.nvmlDeviceGetPowerUsage(handle), .001), ('clock_hertz', lambda: nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_GRAPHICS), 1e6)]:
                    try: metrics[key].add_metric(label, call()*scale)
                    except nv.NVMLError: pass
            up.add_metric([], 1)
        except nv.NVMLError:
            up.add_metric([], 0)
        finally:
            if initialized:
                try: nv.nvmlShutdown()
                except nv.NVMLError: pass
        yield up
        yield from metrics.values()

if __name__ == '__main__':
    import pynvml
    import threading
    REGISTRY.register(GPUCollector(pynvml))
    start_http_server(int(os.getenv('PORT', '9400')), addr='0.0.0.0')
    threading.Event().wait()
