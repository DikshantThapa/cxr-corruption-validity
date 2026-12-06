import sys, numpy as np; sys.path.insert(0, "code"); import corruptions as C
a = (np.random.default_rng(0).random((256, 256)) * 255).astype(np.uint8)
assert len(C.FAMILIES) == 10
for f in C.FAMILIES:
    prev = None
    for s in C.SEV:
        o = C.apply(a, f, s, "img1"); assert o.shape == a.shape and o.dtype == np.uint8
        assert np.array_equal(o, C.apply(a, f, s, "img1")), f"{f} not deterministic"   # same pixels for every model
        d = np.abs(o.astype(float) - a).mean(); assert d > 0, f"{f} sev{s} no-op"
        if prev is not None and f != "brightness": assert d >= prev - 1e-9 or f in ("jpeg",), f"{f} severity not monotone {prev}->{d}"
        prev = d
assert not np.array_equal(C.apply(a, "gaussian_noise", 2, "img1"), C.apply(a, "gaussian_noise", 2, "img2"))  # different images get different noise
print("corruption tests OK", C.suite_hash())
