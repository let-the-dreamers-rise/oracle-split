from oracle_split.sources import scan_source

SRC = """
def test_bare():
    assert f(2.0) == approx(0.12345, rel=1e-6)

def test_comment():
    # Smith 1990, table 2
    assert f(2.0) == approx(0.12345)

# worked by hand
def test_above():
    assert_allclose(f(2.0), [0.5, 1.2345], rtol=1.2345)

def test_tolerance_only():
    assert_allclose(f(2.0), 0.5, rtol=1.2345e-7)

def test_doc():
    '''Value from the paper.'''
    assert abs(f(1) - 3.14159) < 0.1

class TestX:
    def test_in_class(self):
        self.assertAlmostEqual(f(1), 3.14159)  # noqa

def test_input_only():
    x = f(1.23456)
    assert x > 0
    assert f(1.23456) == 2

def test_variable():
    data = np.array([1.2345, 2.3456])
    expected = 0.98765
    assert np.isclose(f(data), expected)
"""


def test_scan_source_reports_each_kind():
    got = {name: (n, explained) for name, _, n, explained in scan_source(SRC)}
    assert got == {
        "test_bare": (1, False), "test_comment": (1, True), "test_above": (1, True),
        "test_doc": (1, True), "test_in_class": (1, False), "test_variable": (1, False),
    }
