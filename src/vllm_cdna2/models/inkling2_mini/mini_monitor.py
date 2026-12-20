"""Sample device state from the host while a Mini job runs."""
import sys
import time
from pathlib import Path

from .io import append
from .telemetry import snapshot

if __name__ == "__main__":
    while True:
        append(Path(sys.argv[1]), dict(snapshot(), timestamp=time.time(), monotonic=time.perf_counter()))
        time.sleep(1)
