#!/usr/bin/env python3
import sys
from mpi4py import MPI
import numpy as np
from scipy.signal import convolve2d
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
print(rank)

N = int(sys.argv[1])
X = int(sys.argv[2])
Y = int(sys.argv[3])
I = int(sys.argv[4])
k = np.array([[1,1,1],[1,0,1],[1,1,1]])

grid = [(x,y) for x in range(X) for y in range(Y)]
x,y = grid[rank]

rng = np.random.default_rng(rank)
local_data = rng.choice([0,1], (N,N), p=[0.9,0.1])

#if rank == 4:
#    local_data[1,0] = 1
#    local_data[2,1] = 1
#    local_data[2,2] = 1
#    local_data[1,2] = 1
#    local_data[0,2] = 1

single_zero = np.zeros((1, 1), int)

def coord2rank(x,y):
    return grid.index((x,y))

for i in range(I):
    reqs = []
    if y-1 >= 0:
        # Send bottom row to lower grid
        reqs.append(comm.isend(local_data[-1,:], dest=coord2rank(x,y-1), tag=i))
    if x+1 < X and y-1 >= 0:
        # Send bottom right to lower right grid
        reqs.append(comm.isend(local_data[-1,-1], dest=coord2rank(x+1,y-1), tag=i))
    if x+1 < X and y+1 < Y:
        # Send top right to upper right grid
        reqs.append(comm.isend(local_data[0,-1], dest=coord2rank(x+1,y+1), tag=i))
    if y+1 < Y:
        # Send top row to upper grid
        reqs.append(comm.isend(local_data[0,:], dest=coord2rank(x,y+1), tag=i))
    if x-1 >= 0 and y-1 >= 0:
        # Send bottom left to bottom left grid
        reqs.append(comm.isend(local_data[-1,0], dest=coord2rank(x-1,y-1), tag=i))
    if x-1 >= 0 and y+1 < Y:
        # Send top left to top left grid
        reqs.append(comm.isend(local_data[0,0], dest=coord2rank(x-1,y+1), tag=i))
    if x+1 < X:
        # Send right row to right grid
        reqs.append(comm.isend(local_data[:,-1], dest=coord2rank(x+1,y), tag=i))
    if x-1 >= 0:
        # Send left row to left grid
        reqs.append(comm.isend(local_data[:,0], dest=coord2rank(x-1,y), tag=i))


    if y+1 < Y:
        top = np.atleast_2d(comm.recv(source=coord2rank(x,y+1), tag=i))
        if x+1 < X:
            top_right = np.atleast_2d(comm.recv(source=coord2rank(x+1,y+1), tag=i))
        else:
            top_right = single_zero
        if x-1 >= 0:
            top_left = np.atleast_2d(comm.recv(source=coord2rank(x-1,y+1), tag=i))
        else:
            top_left = single_zero
    else:
        top = np.zeros((1, N), int)
        top_right = single_zero
        top_left = single_zero
    if y-1 >= 0:
        bottom = np.atleast_2d(comm.recv(source=coord2rank(x,y-1), tag=i))
        if x+1 < X:
            bottom_right = np.atleast_2d(comm.recv(source=coord2rank(x+1,y-1), tag=i))
        else:
            bottom_right = single_zero
        if x-1 >= 0:
            bottom_left = np.atleast_2d(comm.recv(source=coord2rank(x-1,y-1), tag=i))
        else:
            bottom_left = single_zero
    else:
        bottom = np.zeros((1,N), int)
        bottom_right = single_zero
        bottom_left = single_zero
    if x+1 < X:
        right = np.atleast_2d(comm.recv(source=coord2rank(x+1,y), tag=i)).T
    else:
        right = np.zeros((N, 1), int)
    if x-1 >= 0:
        left = np.atleast_2d(comm.recv(source=coord2rank(x-1,y), tag=i)).T
    else:
        left = np.zeros((N, 1), int)

    full_view = np.block([[top_left, top, top_right], [left, local_data, right], [bottom_left, bottom, bottom_right]])
    
    current_positions = local_data.astype(bool)
    neighs = convolve2d(full_view, k, mode="valid")

    np.save(f"states/{rank}-{i}.npy", full_view)
    np.save(f"states/neighs-{rank}-{i}.npy", neighs)
    np.save(f"states/localdata-{rank}-{i}.npy", local_data)
    local_data[current_positions & (neighs<2)] = 0
    local_data[current_positions & ((neighs==2) | (neighs==3))] = 1
    local_data[current_positions & (neighs>3)] = 0
    local_data[np.logical_not(current_positions) & (neighs==3)] = 1
    MPI.Request.Waitall(reqs)
