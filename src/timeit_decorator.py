import functools
import inspect
import os
import time


def timeit_decorator(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        elapsed_time = time.time() - start_time
        file_name = os.path.basename(inspect.getfile(func))
        print(f"{func.__name__} in {file_name} took {elapsed_time:.4f} seconds")
        return result
    return wrapper
