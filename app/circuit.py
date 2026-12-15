"""Per-process circuit breaker with one half-open probe."""
import asyncio
import time

class CircuitOpen(Exception): pass

class CircuitBreaker:
    def __init__(self, threshold=3, cooldown=15, clock=time.monotonic):
        if threshold < 1 or cooldown <= 0: raise ValueError('invalid circuit settings')
        self.threshold, self.cooldown, self.clock = threshold, cooldown, clock
        self.failures, self.opened_at, self.probing = 0, None, False
        self.lock = asyncio.Lock()

    async def acquire(self):
        async with self.lock:
            if self.opened_at is None: return False
            if self.clock() - self.opened_at < self.cooldown or self.probing: raise CircuitOpen()
            self.probing = True
            return True

    async def success(self, probe=False):
        async with self.lock:
            if self.opened_at is None or probe:
                self.failures = 0; self.opened_at = None; self.probing = False

    async def failure(self, probe=False):
        async with self.lock:
            if probe:
                self.opened_at = self.clock(); self.probing = False; return
            if self.opened_at is None:
                self.failures += 1
                if self.failures >= self.threshold: self.opened_at = self.clock()

    async def cancel(self, probe=False):
        if probe:
            async with self.lock: self.probing = False
