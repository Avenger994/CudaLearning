
#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include "CuVecDefinition.h"

#include <stdio.h>

__global__ void vectorAddKernel(int* a, int* b, int* c, int N) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        c[idx] = a[idx] + b[idx];
    }
}


C_TYPE CUDA_API void VectorAdd(int* a, int* b, int* c, int N)
{
    int* Device_a, * Device_b, *Device_c;
    size_t Size = N * sizeof(int);

    cudaMalloc((void**)&Device_a, Size);
    cudaMalloc((void**)&Device_b, Size);
    cudaMalloc((void**)&Device_c, Size);

    cudaMemcpy(Device_a, a, Size, cudaMemcpyHostToDevice);
    cudaMemcpy(Device_b, b, Size, cudaMemcpyHostToDevice);

    int ThreadPerBlock = 256;
    int BlocksPerGrid = (N + ThreadPerBlock) / ThreadPerBlock;

    vectorAddKernel<<<BlocksPerGrid, ThreadPerBlock>>>(Device_a, Device_b, Device_c, N);

    cudaMemcpy(c, Device_c, Size, cudaMemcpyDeviceToHost);

    cudaFree(Device_a);
    cudaFree(Device_b);
    cudaFree(Device_c);
}