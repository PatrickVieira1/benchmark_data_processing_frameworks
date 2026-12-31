from benchmark.timing import timeit_decorator


def test_decorator_returns_result(capsys):
    @timeit_decorator
    def add(a, b):
        return a + b

    assert add(2, 3) == 5
    assert 'add' in capsys.readouterr().out
