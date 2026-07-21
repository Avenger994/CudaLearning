import CudaCppLink as Cu
import numpy as np
import ctypes

N = 100
a = np.array(range(N), dtype=np.int32)
b = np.array(range(N, 2*N), dtype=np.int32)
c = np.zeros(N, dtype=np.int32)

Cu.lib.VectorAdd(
    a.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    b.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    N)

Index = 2
if Index < N:
    print(f"{a[Index]} x {b[Index]} = {c[Index]}")