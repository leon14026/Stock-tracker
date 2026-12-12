import pandas as pd

from stocktracker import fingerprint


def test_fingerprint_sees_changes_and_ignores_float_noise_when_asked():
    a = pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=pd.Index([0, 1, 2], name="i"))
    same = a.copy()
    noisy = a + 1e-12
    changed = a.copy()
    changed.iloc[1, 0] = 2.5
    assert fingerprint.frame(a) == fingerprint.frame(same)
    assert fingerprint.frame(a) != fingerprint.frame(noisy)               # exact: any change shows
    assert fingerprint.frame(a, 6) == fingerprint.frame(noisy, 6)         # rounded: noise ignored
    assert fingerprint.frame(a, 6) != fingerprint.frame(changed, 6)       # a real change still shows
    assert fingerprint.env()["python"]
