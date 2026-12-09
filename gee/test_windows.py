"""Offline checks for ndvi_windows.py. Run: python gee/test_windows.py  (needs only numpy)."""
from datetime import date

import numpy as np

from ndvi_windows import (DN_MAX_VALID, QFLAG_REJECT_MASK, band, build_windows, dekad_end,
                          dekad_starts, stack_band_names)

START, END = date(2019, 1, 1), date(2026, 1, 1)

# --- dekad calendar: 252 dekads in 2019-2025, as in the downloaded data
ds = dekad_starts(START, END)
assert len(ds) == 252 and ds[0] == date(2019, 1, 1) and ds[-1] == date(2025, 12, 21)
assert dekad_end(date(2019, 2, 21)) == date(2019, 3, 1)
assert dekad_end(date(2019, 12, 21)) == date(2020, 1, 1)
assert dekad_end(date(2019, 1, 11)) == date(2019, 1, 21)

# --- windows
m = build_windows(START, END, "month")
assert len(m) == 84 and m[0].label == date(2019, 1, 1) and m[-1].label == date(2025, 12, 1)
assert all(len(w.dekads) == 3 for w in m) and m[-1].end == END
assert m[1].start == date(2019, 2, 1) and m[1].end == date(2019, 3, 1)
assert len(build_windows(START, END, "dekad")) == 252
k2 = build_windows(START, END, "k_dekads", k=2)
assert len(k2) == 126 and k2[0].end == date(2019, 1, 21)
assert len(build_windows(START, END, "k_dekads", k=5)) == 50          # 252 // 5, incomplete tail dropped
assert len(build_windows(date(2019, 1, 11), date(2019, 4, 1), "month")) == 2   # partial January dropped
assert [w.label for w in build_windows(date(2019, 1, 1), date(2019, 3, 1), "month")] == [date(2019, 1, 1), date(2019, 2, 1)]

# --- band names of a yearly stack: 36 dekads x 4 variables, fixed order
names = stack_band_names(2019)
assert len(names) == 144 and names[:4] == ["NDVI_20190101", "UNC_20190101", "NOBS_20190101", "QFLAG_20190101"]
assert names[-1] == "QFLAG_20191221" and band("NDVI", date(2019, 1, 11)) == "NDVI_20190111"

# --- QA rule must match scripts/05_qa_filter_ndvi.py: 16 of the 256 QFLAG patterns are clean
q = np.arange(256)
dn = np.full(256, 125)
ok = (dn >= 0) & (dn <= DN_MAX_VALID) & (q >= 0) & (q < 255) & ((q & QFLAG_REJECT_MASK) == 0)
assert ok.sum() == 16, ok.sum()   # bits 0,2,4,6 are free: 2**4 clean patterns, same as the repo self-check
assert not ok[2] and not ok[8] and not ok[32] and not ok[128] and ok[0] and ok[1] and ok[4]
for v, expected in [(0, True), (250, True), (251, False), (255, False), (-32768, False)]:
    assert bool((v >= 0) & (v <= DN_MAX_VALID)) is expected

print("all offline checks passed")
