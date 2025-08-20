#!/usr/bin/env python3

import time
import numpy as np
from numba import jit
from scipy.stats import norm

r = norm.cdf(np.linspace(-10,10,8192)) # Provide list but not function
u = np.clip(np.random.randn(100_000_000),-10,10)

# The vector r contains uniform samples of a function over the region [-10,10]. Define a function that, given a vector of values in [-10,10], outputs the approximate value of the function at each value.

# Plotting a histogram of the output of the function should show roughly a flat line

# Challenge, use this approach to outperform scipy.stats.norm.cdf for 100_000_000 values with the approximation

# Slow python implementation
def approx1(x,r):
    lower_bound = -10
    upper_bound = 10
    N = len(r)
    d = (upper_bound-lower_bound)/(N-1)
    return [r[round((t-lower_bound)/d)] for t in x]

# Calculation performed with scipy
data = norm.cdf(u)

# Numpy implementation
# This is probably the fastest way to do this
# Indeed, outperforms norm.cdf for 100_000_000 values
def approx2(x, r):
    lower_bound = -10
    upper_bound = 10
    N = len(r)
    d = (upper_bound-lower_bound)/(N-1)
    return r[np.rint((x-lower_bound)/d).astype(int)]

# Numba compilation of python approach
# Not faster than numpy approach
@jit(nopython=True)
def approx3(x,r):
    lower_bound = -10
    upper_bound = 10
    N = len(r)
    d = (upper_bound-lower_bound)/(N-1)
    return [r[round((t-lower_bound)/d)] for t in x]