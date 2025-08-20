#!/usr/bin/env python3
import time
import numpy as np
from numba import jit

COUNT=5000

# Problem: Compute Pi by estimating the area fo a unit circle in the region [0,1] x [0,1]
# Use a discrete grid of (i/N, j/N) for i,j in 0,1,2,...,N
# Use interior of circle
# x^2 + y^2 < 1 \iff i^2/N^2 + j^2/N^2 < 1 \iff i^2 + j^2 < N^2
# Calculate number of points in grid within region as, say, s
# Then pi is approximately 4*s/N^2

# Implement algorithm above using Base Python, Numpy and Numba
# Numba will be fastest in this case as numba can perform the computation without allocating arrays in memory
# Numpy achieves reasonable performance and uses broadcasting by operating on (N,1) and (1,N) arrays (instead of an (N,N) array) to achieve reasonable performance
# I don't think it's possible to beat or match Numba with Numpy for this problem
# Of course, Python implementation is interpreted and slow
# All implementations are single core

# Python implementation - two for loops and helper function
def in_circle(x, y, N2):
    return x**2 + y**2 < N2

def est_pi1(N):
    x_r = range(N+1)
    y_r = range(N+1)
    s=0
    N2=N**2
    for x in x_r:
        for y in y_r:
            s += in_circle(x, y, N2)
    return 4*s/N2

# In Python, function calls have overhead. Improve performance by inlining function
def est_pi2(N):
    x_r = range(N+1)
    y_r = range(N+1)
    s=0
    N2=N**2
    for x in x_r:
        for y in y_r:
            s += x**2 + y**2 < N2
    return 4*s/N2

# Appears to be vectorised but uses slow python routines and impacted by function call overhead
# No speedup
def est_pi3(N):
    x_r = range(N+1)
    y_r = range(N+1)
    s=0
    N2=N**2
    def in_circle(x):
        return x[0]**2+x[1]**2<N2
    s = sum(map(in_circle, [(x,y) for x in x_r for y in y_r]))
    return 4*s/N2

# Numpy approach. Uses broadcasting and column and row vector for good performance
# This approach of adding dimensions is useful for workin on high dimensional datasets in my opinion
# Uses hypot function which calculates sqrt(x^2+y^2). Suboptimal because it's sufficient for us to know x^2+y^2.
# Interesting note: there is an issue open since 2013 to implement an abs2 routine that would calculate x^2+y^2
# https://github.com/numpy/numpy/issues/3994
def est_pi4(N):
    x_r = np.arange(N+1)
    y_r = np.atleast_2d(np.arange(N+1)).T
    h = np.hypot(x_r, y_r)
    return 4 * np.sum(h < N)/(N**2)

# Use multiple power calls to calculate powers
# Signifcant speedup
def est_pi5(N):
    x_r = np.arange(N+1)
    y_r = np.atleast_2d(np.arange(N+1)).T
    h = np.power(x_r, 2) + np.power(y_r, 2) < N**2
    return 4 * np.sum(h)/(N**2)

# Same as above but use sparse=True to also use broadcasting as in est_pi4
# slight speedup
def est_pi6(N):
    x_r = np.arange(N+1)
    y_r = np.arange(N+1)
    x,y = np.meshgrid(x_r, y_r, sparse=True)
    h = np.power(x,2) + np.power(y,2) < N**2
    return 4 * np.sum(h)/(N**2)

# Use numba jit
# Best performance as intermediate vectors not needed
# I don't think it is possible to beat this single core in python
@jit(nopython=True)
def est_pi7(N):
    x_r = range(N+1)
    y_r = range(N+1)
    s=0
    N2=N**2
    for x in x_r:
        for y in y_r:
            s += x**2 + y**2 < N2
    return 4*s/N2