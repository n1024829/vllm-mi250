













def oracle(raw, scales):
    import numpy as np
    # Independent float64 sign/magnitude evaluation. Keep the sign on zero.
    p = np.stack((raw & 15, raw >> 4), axis=-1).reshape(*raw.shape[:-1], raw.shape[-1]*2)
    q = np.array([0, .5, 1, 1.5, 2, 3, 4, 6])[p & 7] * np.where((p & 8) != 0, -1., 1.)
    e = (scales & 127).astype(np.int64) >> 3
    m = scales & 7
    sc = np.where(e == 0, m / 512., (1 + m / 8.) * np.exp2(e - 7))
    sc[(scales & 127) == 127] = np.nan
    sc *= np.where((scales & 128) != 0, -1., 1.)
    return (q * np.repeat(sc, 16, axis=-1)).astype(np.float16)
