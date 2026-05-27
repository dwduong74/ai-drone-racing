import time
import functools
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("LatencyProfiler")

class LatencyProfiler:
    _profiles = {}

    @classmethod
    def profile(cls, name=None):
        def decorator(func):
            func_name = name or func.__name__
            if func_name not in cls._profiles:
                cls._profiles[func_name] = {'count': 0, 'total_time': 0.0, 'max_time': 0.0}

            @functools.wraps(func)
            def wrapper(*args, **kwargs):
                start_time = time.perf_counter()
                result = func(*args, **kwargs)
                end_time = time.perf_counter()

                duration = (end_time - start_time) * 1000  # Convert to ms
                cls._profiles[func_name]['count'] += 1
                cls._profiles[func_name]['total_time'] += duration
                cls._profiles[func_name]['max_time'] = max(cls._profiles[func_name]['max_time'], duration)

                return result
            return wrapper
        return decorator

    @classmethod
    def record(cls, name, duration_ms):
        if name not in cls._profiles:
            cls._profiles[name] = {'count': 0, 'total_time': 0.0, 'max_time': 0.0}
        cls._profiles[name]['count'] += 1
        cls._profiles[name]['total_time'] += duration_ms
        cls._profiles[name]['max_time'] = max(cls._profiles[name]['max_time'], duration_ms)

    @classmethod
    def report(cls):
        print("\n" + "=" * 55)
        print(" Latency Profiling Report (ms)")
        print("=" * 55)
        print(f"{'Component':<30} | {'Count':<8} | {'Avg':<8} | {'Max':<8}")
        print("-" * 55)
        for name, stats in cls._profiles.items():
            avg_time = stats['total_time'] / stats['count'] if stats['count'] > 0 else 0
            print(f"{name:<30} | {stats['count']:<8} | {avg_time:<8.2f} | {stats['max_time']:<8.2f}")
        print("=" * 55 + "\n")
