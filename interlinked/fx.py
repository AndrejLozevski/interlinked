import logging
import numpy as np
import scipy as sp
import interlinked as lnk

log = logging.getLogger(__name__)


#--| Functions |------------------------------------------------------------------------#

# Standardizes the vector or function
def standardize(v):
    mu    = v.mean()
    sigma = v.std()
    return (v - mu) / sigma

# Takes the geometric mean of a vector or function
def gmean(v, cum=False, roll=0):
    lnv = np.log(v)
    if roll > 0:
        if roll % 2 == 0:
            roll += 1

        n    = roll
        pad  = np.pad(lnv, pad_width=roll//2, mode='reflect')
        krnl = np.ones(roll, np.float32)
        _sum = np.convolve(pad, krnl, mode='valid')
    elif cum:
        n    = np.arange(len(v))
        _sum = np.cumsum(lnv)
    else:
        n    = len(v)
        _sum = np.sum(lnv)
    return np.exp(_sum / n)

# Takes the harmonic mean of a vector or function
def hmean(v, cum=False, roll=0):
    rv = 1 / v
    if roll > 0:
        if roll % 2 == 0:
            roll += 1

        n    = roll
        pad  = np.pad(rv, pad_width=roll//2, mode='reflect')
        krnl = np.ones(roll, np.float32)
        _sum = np.convolve(pad, krnl, mode='valid')
    elif cum:
        n    = np.arange(len(v))
        _sum = np.cumsum(rv)
    else:
        n    = len(v)
        _sum = np.sum(rv)
    return n / _sum

# Takes the L1 norm of a vector or function
def L1n(v, cum=False, roll=0):
    if roll > 0:
        if roll % 2 == 0:
            roll += 1

        pad  = np.pad(np.abs(v), pad_width=roll//2, mode='reflect')
        krnl = np.ones(roll, np.float32)
        norm = np.convolve(pad, krnl, mode='valid')
    elif cum:
        norm = np.cumsum(np.abs(v))
    else:
        norm = np.sum(np.abs(v))
    return norm
    
# Takes the L2 norm of a vector or function
def L2n(v, cum=False, roll=0):
    if roll > 0:
        if roll % 2 == 0:
            roll += 1

        pad  = np.pad(v**2, pad_width=roll//2, mode='reflect')
        krnl = np.ones(roll, np.float32)
        _sum = np.convolve(pad, krnl, mode='valid')
    elif cum:
        _sum = np.cumsum(v**2)
    else:
        _sum = np.sum(v**2)
    norm = np.sqrt(_sum)
    return norm

# Takes the Ln norm of a vector or function
def Lnn(v, n, cum=False, roll=0):
    if roll > 0:
        if roll % 2 == 0:
            roll += 1

        pad  = np.pad(v**n, pad_width=roll//2, mode='reflect')
        krnl = np.ones(roll, np.float32)
        _sum = np.convolve(pad, krnl, mode='valid')
    elif cum:
        _sum = np.cumsum(n**n)
    else:
        _sum = np.sum(n**n)
    norm = _sum**(1/n)
    return norm

# Takes the root mean square of a vector or function
def rms(v, cum=False, roll=0):
    if roll > 0:
        if roll % 2 == 0:
            roll += 1

        n    = roll
        pad  = np.pad(v**2, pad_width=roll//2, mode='reflect')
        krnl = np.ones(roll, np.float32)
        _sum = np.convolve(pad, krnl, mode='valid')
    elif cum:
        n    = np.arange(len(v))
        _sum = np.cumsum(v**2)
    else:
        n    = len(v)
        _sum = np.sum(v**2)
    return np.sqrt(_sum / n)

# Takes the root mean square error of a vector or function
def rmse(v, r=None, cum=False, roll=0):
    r = r if r is not None else v.mean()
    _v = v - r
    return rms(_v, cum, roll)

# Takes the dot product of two vectors or inner product of two functions
def dot(v1, v2, cum=False, roll=0):
    if roll > 0:
        if roll % 2 == 0:
            roll += 1

        pad  = np.pad(v1 * v2, pad_width=roll//2, mode='reflect')
        krnl = np.ones(roll, np.float32)
        _sum = np.convolve(pad, krnl, mode='valid')
    elif cum:
        _sum = np.cumsum(v1 * v2)
    else:
        _sum = np.sum(v1 * v2)
    return _sum
inner = dot

# Takes the distance between two vectors or functions
def dist(v1, v2, cum=False, roll=0):
    if roll > 0:
        if roll % 2 == 0:
            roll += 1

        pad  = np.pad((v1 - v2)**2, pad_width=roll//2, mode='reflect')
        krnl = np.ones(roll, np.float32)
        _sum = np.convolve(pad, krnl, mode='valid')
    elif cum:
        _sum = np.cumsum((v1 - v2)**2)
    else:
        _sum = np.sum((v1 - v2)**2)
    return np.sqrt(_sum)

# Takes the cosine similarity of two vectors or functions
def sim(v1, v2, cum=False, roll=0):
    num = dot(v1, v2, cum, roll)
    den = L2n(v1, cum, roll) * L2n(v2, cum, roll)
    return num / den

# Takes the covariance of two vectors or functions
def cov(v1, v2, r1=None, r2=None, cum=False, roll=0): 
    r1 = r1 if r1 is not None else v1.mean()
    _v1 = v1 - r1

    r2 = r2 if r2 is not None else v2.mean()
    _v2 = v2 - r2

    num = dot(_v1, _v2, cum, roll)
    den = len(v1) if roll == 0 else roll
    return num / den

# Takes the pearson correlation of two vectors or functions
def corr(v1, v2, r1=None, r2=None, cum=False, roll=0): 
    r1 = r1 if r1 is not None else v1.mean()
    r2 = r2 if r2 is not None else v2.mean()

    _v1 = v1 - r1
    _v2 = v2 - r2

    num = dot(_v1, _v2, cum, roll)
    den = L2n(_v1, cum, roll) * L2n(_v2, cum, roll)
    return num / den
pearson = corr

# Takes the autocovariance of a vector or function
def autocov(v, r):
    r = r if r is not None else v.mean()
    _v = v - r

    num = np.empty(len(v), np.float32)
    for i in range(len(v)):
        num[i] = dot(_v, np.roll(_v, i))
    den = len(v)
    return num / den

# Takes the autocorrelation of a vector or function
def autocorr(v, r):
    r = r if r is not None else v.mean()
    _v = v - r

    num = np.empty(len(v), np.float32)
    for i in range(len(v)):
        num[i] = dot(_v, np.roll(_v, i))
    den = L2n(_v)**2
    return num / den

# Takes the cross-covariance of two vectors or functions
def xcov(v1, v2, r):
    r1 = r1 if r1 is not None else v1.mean()
    _v1 = v1 - r1

    r2 = r2 if r2 is not None else v2.mean()
    _v2 = v2 - r2

    num = np.empty(len(v), np.float32)
    for i in range(len(v)):
        num[i] = dot(_v, np.roll(_v, i))
    den = len(v)
    return num / den

# Takes the cross-correlation of two vectors or functions
def xcorr(v1, v2, r):
    r1 = r1 if r1 is not None else v1.mean()
    _v1 = v1 - r1

    r2 = r2 if r2 is not None else v2.mean()
    _v2 = v2 - r2

    num = np.empty(len(v), np.float32)
    for i in range(len(v)):
        num[i] = dot(_v1, np.roll(_v2, i))
    den = L2n(_v1) * L2n(_v2)
    return num / den

