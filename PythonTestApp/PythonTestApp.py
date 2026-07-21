import CuVector as cv
import numpy as np
import random
import time as t

def AddVectorCPU(a, b, N):
    c = [0 for _ in range(N)]
    for i in range(N):
        c[i] = a[i] + b[i]
    return c;

def NumpyTestGPU(n):
    #print("Preparing Numpy Data..")
    A = np.random.randint(0, n, size=n, dtype=np.int32)
    B = np.random.randint(0, 2*n, size=n, dtype=np.int32)
    C = np.zeros(n, dtype=np.int32)

    #print("Starting GPU Benchmark..")
    SGPU = t.perf_counter()
    R = cv.npVectorAdd(A, B, C, n)
    EGPU = t.perf_counter()

    GTime = (EGPU - SGPU) * 1000
    return GTime;

def TestGPU(A, B, n):
    SGPU = t.perf_counter()
    R = cv.vectorAdd(A, B, n)
    EGPU = t.perf_counter()
    
    return (EGPU - SGPU) * 1000

def GPUWarmUp():
    cv.vectorAdd([1], [1], 1)


print("Preparing Data..")

N = 10000000;
a = [random.randint(0, N) for _ in range(N)]
b = [random.randint(0, N) for _ in range(N)]

print("Starting Benchmark..")

startCPU = t.perf_counter()
CPUResult = AddVectorCPU(a, b, N)
EndCPU = t.perf_counter()

CPUTime = (EndCPU - startCPU) * 1000
print(f"CPU Time: {CPUTime:.6f}ms")

GPUWarmUp()

GPUTime = NumpyTestGPU(N);#TestGPU(a, b, N)
print(f"GPU Time: {GPUTime:.6f}ms")

if GPUTime < CPUTime:
    print("GPU Wins!")
else:
    print("CPU Wins!")