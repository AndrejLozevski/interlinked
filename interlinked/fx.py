import logging
import numpy as np
import scipy as sp
import interlinked as lnk

log = logging.getLogger(__name__)


#--| Utilities |------------------------------------------------------------------------#

# Creates a centered gaussian kernel
def gaussian_kernel(w, sigma, mode='center'):
    if w % 2 == 0:
        w += 1

    x = np.arange(w)

    if mode == 'center':
        c = w//2
    elif mode == 'left':
        c = 0
    elif mode == 'right':
        c = w - 1
    else:
        lnk.meta.Error("Invalid gaussian kernel type: '%s'", mode, error=ValueError)

    krnl = np.exp(-0.5 * ((x - c) / sigma)**2 )
    return krnl * (w / krnl.sum())


#--| Functions |------------------------------------------------------------------------#

# Takes the rolling sum of a vector or function
def rsum(v, w, sigma=0, mode='center'):
    pad  = np.pad(v, pad_width=w//2, mode='reflect')
    if sigma == 0:
        krnl = np.ones(w, np.float32)
    else:
        krnl = gaussian_kernel(w, sigma)
    return np.convolve(pad, krnl, mode='valid')

# Standardizes the vector or function
def standardize(v):
    mu    = v.mean()
    sigma = v.std()
    return (v - mu) / sigma

# Takes the geometric mean of a vector or function
def gmean(v, cum=False, w=0, sigma=0, mode='center'):
    lnv = np.log(v)
    if w > 0:
        if w % 2 == 0:
            w += 1

        n    = w
        _sum = rsum(lnv, w, sigma)
    elif cum:
        n    = np.arange(len(v))
        _sum = np.cumsum(lnv)
    else:
        n    = len(v)
        _sum = np.sum(lnv)
    return np.exp(_sum / n)

# Takes the harmonic mean of a vector or function
def hmean(v, cum=False, w=0, sigma=0, mode='center'):
    rv = 1 / v
    if w > 0:
        if w % 2 == 0:
            w += 1

        n    = w
        _sum = rsum(rv, w, sigma)
    elif cum:
        n    = np.arange(len(v))
        _sum = np.cumsum(rv)
    else:
        n    = len(v)
        _sum = np.sum(rv)
    return n / _sum

# Takes the L1 norm of a vector or function
def L1n(v, cum=False, w=0, sigma=0, mode='center'):
    if w > 0:
        if w % 2 == 0:
            w += 1

        norm = rsum(np.abs(v), w, sigma)
    elif cum:
        norm = np.cumsum(np.abs(v))
    else:
        norm = np.sum(np.abs(v))
    return norm
    
# Takes the L2 norm of a vector or function
def L2n(v, cum=False, w=0, sigma=0, mode='center'):
    if w > 0:
        if w % 2 == 0:
            w += 1

        _sum = rsum(v**2, w, sigma)
    elif cum:
        _sum = np.cumsum(v**2)
    else:
        _sum = np.sum(v**2)
    norm = np.sqrt(_sum)
    return norm

# Takes the Ln norm of a vector or function
def Lnn(v, n, cum=False, w=0, sigma=0, mode='center'):
    if w > 0:
        if w % 2 == 0:
            w += 1

        _sum = rsum(v**n, w, sigma)
    elif cum:
        _sum = np.cumsum(n**n)
    else:
        _sum = np.sum(n**n)
    norm = _sum**(1/n)
    return norm

# Takes the root mean square of a vector or function
def rms(v, cum=False, w=0, sigma=0, mode='center'):
    if w > 0:
        if w % 2 == 0:
            w += 1

        n    = w
        _sum = rsum(v**2, w, sigma)
    elif cum:
        n    = np.arange(len(v))
        _sum = np.cumsum(v**2)
    else:
        n    = len(v)
        _sum = np.sum(v**2)
    return np.sqrt(_sum / n)

# Takes the root mean square error of a vector or function
def rmse(v, r=None, cum=False, w=0, sigma=0, mode='center'):
    r = r if r is not None else v.mean()
    _v = v - r
    return rms(_v, cum, w, sigma)

# Takes the dot product of two vectors or inner product of two functions
def dot(v1, v2, cum=False, w=0, sigma=0, mode='center'):
    if w > 0:
        if w % 2 == 0:
            w += 1

        _sum = rsum(v1 * v2, w, sigma)
    elif cum:
        _sum = np.cumsum(v1 * v2)
    else:
        _sum = np.sum(v1 * v2)
    return _sum
inner = dot

# Takes the distance between two vectors or functions
def dist(v1, v2, cum=False, w=0, sigma=0, mode='center'):
    if w > 0:
        if w % 2 == 0:
            w += 1

        _sum = rsum((v1 - v2)**2, w, sigma)
    elif cum:
        _sum = np.cumsum((v1 - v2)**2)
    else:
        _sum = np.sum((v1 - v2)**2)
    return np.sqrt(_sum)

# Takes the cosine similarity of two vectors or functions
def sim(v1, v2, cum=False, w=0, sigma=0, mode='center'):
    num = dot(v1, v2, cum, w, sigma)
    den = L2n(v1, cum, w, sigma) * L2n(v2, cum, w, sigma)
    return num / den

# Takes the covariance of two vectors or functions
def cov(v1, v2, r1=None, r2=None, cum=False, w=0, sigma=0, mode='center'): 
    r1 = r1 if r1 is not None else v1.mean()
    _v1 = v1 - r1

    r2 = r2 if r2 is not None else v2.mean()
    _v2 = v2 - r2

    num = dot(_v1, _v2, cum, w, sigma)
    den = len(v1) if w == 0 else w
    return num / den

# Takes the pearson correlation of two vectors or functions
def corr(v1, v2, r1=None, r2=None, cum=False, w=0, sigma=0, mode='center'): 
    r1 = r1 if r1 is not None else v1.mean()
    r2 = r2 if r2 is not None else v2.mean()

    _v1 = v1 - r1
    _v2 = v2 - r2

    num = dot(_v1, _v2, cum, w, sigma)
    den = L2n(_v1, cum, w, sigma) * L2n(_v2, cum, w, sigma)
    return num / den
pearson = corr

# Takes the autocovariance of a vector or function
def autocov(v, r=None):
    r = r if r is not None else v.mean()
    _v = v - r

    num = np.empty(len(v), np.float32)
    for i in range(len(v)):
        num[i] = dot(_v, np.roll(_v, i))
    den = len(v)
    return num / den

# Takes the autocorrelation of a vector or function
def autocorr(v, r=None):
    r = r if r is not None else v.mean()
    _v = v - r

    num = np.empty(len(v), np.float32)
    for i in range(len(v)):
        num[i] = dot(_v, np.roll(_v, i))
    den = L2n(_v)**2
    return num / den

# Takes the cross-covariance of two vectors or functions
def xcov(v1, v2, r1=None, r2=None):
    r1 = r1 if r1 is not None else v1.mean()
    _v1 = v1 - r1

    r2 = r2 if r2 is not None else v2.mean()
    _v2 = v2 - r2

    num = np.empty(len(v1), np.float32)
    for i in range(len(v1)):
        num[i] = dot(_v, np.roll(_v, i))
    den = len(v)
    return num / den

# Takes the cross-correlation of two vectors or functions
def xcorr(v1, v2, r1=None, r2=None):
    r1 = r1 if r1 is not None else v1.mean()
    _v1 = v1 - r1

    r2 = r2 if r2 is not None else v2.mean()
    _v2 = v2 - r2

    num = np.empty(len(v1), np.float32)
    for i in range(len(v1)):
        num[i] = dot(_v1, np.roll(_v2, i))
    den = L2n(_v1) * L2n(_v2)
    return num / den

