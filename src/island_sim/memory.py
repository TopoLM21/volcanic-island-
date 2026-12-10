"""Estimate temporary array headroom on a Linux host or in a memory cgroup."""

from pathlib import Path


def _integer_file(path):
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def available_memory_bytes():
    candidates = []
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                candidates.append(int(line.split()[1]) * 1024)
                break
    except (OSError, ValueError):
        pass

    # A process can be constrained by any ancestor of its cgroup. Container
    # mount namespaces can also present that cgroup directly at the root.
    root = Path("/sys/fs/cgroup")
    try:
        groups = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        groups = []
    for group in groups:
        _, controllers, relative = group.split(":", 2)
        if controllers and "memory" not in controllers.split(","):
            continue
        mount = root / "memory" if controllers else root
        limit, used = ("memory.limit_in_bytes", "memory.usage_in_bytes") if controllers else ("memory.max", "memory.current")
        # Some namespaced kernels report the path relative to an ancestor
        # outside our mount. Always include the visible mount root.
        dirs = [mount]
        path = mount
        for part in Path(relative).parts:
            if part not in ("/", ".", ".."):
                path = path / part
                dirs.append(path)
        for directory in dirs:
            maximum = _integer_file(directory / limit)
            current = _integer_file(directory / used) if maximum is not None else None
            if current is not None:
                candidates.append(max(0, maximum - current))
    return min(candidates) if candidates else None


def require_memory(nbytes):
    available = available_memory_bytes()
    if available is not None and nbytes + 64 * 1024**2 > available:
        raise MemoryError(
            f"Для этого участка сетки требуется ещё около {nbytes / 1024**3:.2f} ГиБ "
            f"свободной памяти. Доступно {available / 1024**3:.2f} ГиБ."
        )
