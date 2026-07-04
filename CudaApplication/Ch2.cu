#include "Ch2.h"
#include <iostream>
#include <chrono>


//SIMD, single instructure multiple data

//Ch2 here correspond to chapter 4 in book

//blocking call: means a call to cuda command which blocks the calling cpu thread until the cuda command is completed
//non-blocking call: means a call to cuda command which dose not block the calling cpu thread until the cuda command is completed

//__global__ : Called from Host to Execute in Device
//__device__ : Called from Device to Execute on Device
//__host__   : Called from Host to Execute on Host

__device__ __forceinline__ int GetGlobalIdx()
{
    return threadIdx.x + blockIdx.x * blockDim.x;
}

__global__ void checkPrimeKernel(long long start, long long end) {
    int tid = GetGlobalIdx();
    long long num = start + (tid * 2);
    if (num > end) return;
    bool isPrime = true;
    if (num <= 1) {
        isPrime = false;
        return;
    }
    if (num == 2) {
        isPrime = true;
        return;
    }
    if (num % 2 == 0) {
        isPrime = false;
        return;
    }
    for (long long i = 3; i * i <= num; i += 2) {
        if (num % i == 0) {
            isPrime = false;
            break;
        }
    }
}

__global__ void vectorAddKernal(float *A, float *B, float *C, int N)
{
    int i = GetGlobalIdx();
    if (i < N)
    {
        C[i] = A[i] * B[i];
    }
}

__global__ void calculateEuclideanDistancekernal(FPoint* LineA, FPoint* LineB, float* Distance, int NumPoint)
{
    int idx = GetGlobalIdx();
    if (idx > NumPoint)
        return;

    float dx = LineA[idx].x - LineB[idx].x;
    float dy = LineA[idx].y - LineB[idx].y;
    float dz = LineA[idx].z - LineB[idx].z;

    Distance[idx] = sqrt(dx * dx + dy * dy + dz * dz);
}

bool CheckPrimeCpu(long long num)
{
    if (num <= 1) return false;
    if (num == 2) return true;
    if (num % 2 == 0) return false;
    for (long long i = 3; i * i <= num; i += 2)
    {
        if (num % i == 0) { return false; }
    }

    return true;
}

void vectorAddCpu(float* A, float* B, float* C, int N)
{
    for (int i = 0; i < N; ++i) 
    {
        C[i] = A[i] + B[i];
    }
}

void DispatchPrimeKernal()
{
    long long start = 100'001LL;
    long long end   =  190'001LL;

    int threadsPerBlock = 256;
    int totalNumbers = (int)(end - start) / 2 + 1;
    int blocksPerGrid = (totalNumbers + threadsPerBlock - 1) / threadsPerBlock;

    cudaEvent_t startEvent, stopEvent;
    cudaEventCreate(&startEvent);
    cudaEventCreate(&stopEvent);

    cudaEventRecord(startEvent, 0); //non-blocking
    checkPrimeKernel<<<blocksPerGrid, threadsPerBlock >>>(start, end);
    cudaEventRecord(stopEvent, 0); //non-blocking
    cudaEventSynchronize(stopEvent); // blocking call

    float gpuDuration = 0;
    cudaEventElapsedTime(&gpuDuration, startEvent, stopEvent);

    std::cout << "Time taken on GPU: " << gpuDuration << " ms" << std::endl;

    cudaEventDestroy(startEvent);
    cudaEventDestroy(stopEvent);

    auto startTime = std::chrono::high_resolution_clock::now();

    for (long long num = start; num <= end; num += 2) {
        CheckPrimeCpu(num);
    }

    auto endTime = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> cpuDuration = endTime - startTime;

    std::cout << "Time taken on CPU: " << std::fixed << cpuDuration.count() << " ms" << std::endl;
    std::cout << "speed up : " << cpuDuration.count() / gpuDuration << std::endl;

}

void DispatchVectors()
{
    int N = 1'000'000;
    size_t size = N * sizeof(float);

    float* h_A = (float*)malloc(size);
    float* h_B = (float*)malloc(size);
    float* h_C = (float*)malloc(size);

    for (int i = 0; i < N; ++i) {
        h_A[i] = static_cast<float>(i);
        h_B[i] = static_cast<float>(i * 2);
    }

    float* d_A;
    float* d_B;
    float* d_C;
    cudaMalloc((void**)&d_A, size);
    cudaMalloc((void**)&d_B, size);
    cudaMalloc((void**)&d_C, size);

    int threadsPerBlock = 1024;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    cudaEvent_t startEvent, stopEvent;
    cudaEventCreate(&startEvent);
    cudaEventCreate(&stopEvent);

    cudaEventRecord(startEvent, 0);
    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

    cudaEventRecord(stopEvent, 0);
    cudaEventSynchronize(stopEvent);

    float gpuCopyTime = 0;
    cudaEventElapsedTime(&gpuCopyTime, startEvent, stopEvent);

    std::cout << std::fixed << "Time to copy data to GPU: " << gpuCopyTime << " ms" << std::endl;

    cudaEventRecord(startEvent, 0);

    vectorAddKernal<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);

    cudaEventRecord(stopEvent, 0);
    cudaEventSynchronize(stopEvent);

    float gpuExecutionTime = 0;
    cudaEventElapsedTime(&gpuExecutionTime, startEvent, stopEvent);

    std::cout << std::fixed << "Time to execute on GPU: " << gpuExecutionTime << " ms" << std::endl;

    cudaEventRecord(startEvent, 0);

    cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);

    cudaEventRecord(stopEvent, 0);
    cudaEventSynchronize(stopEvent);

    float gpuRetrieveTime = 0;
    cudaEventElapsedTime(&gpuRetrieveTime, startEvent, stopEvent);

    std::cout << std::fixed << "Time taken to copy results back GPU: " << gpuRetrieveTime << " ms" << std::endl << std::endl;

    float gpuDuration = (gpuCopyTime + gpuExecutionTime + gpuRetrieveTime);
    std::cout << "Time taken by GPU: " << gpuDuration << " ms" << std::endl;


    cudaEventDestroy(startEvent);
    cudaEventDestroy(stopEvent);


    auto start = std::chrono::high_resolution_clock::now();

    vectorAddCpu(h_A, h_B, h_C, N);

    auto stop = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> cpuDuration = (stop - start);

    std::cout << "Time taken by CPU: " << cpuDuration.count() << " ms" << std::endl;
    std::cout << "========================================== " << std::endl;

    std::cout << "speed up (execution time only): " << cpuDuration.count() / gpuExecutionTime << std::endl;
    std::cout << "speed up (GPU total time): " << cpuDuration.count() / gpuDuration << std::endl;


    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    free(h_A);
    free(h_B);
    free(h_C);

}

void DispatchEucideanDistance()
{
    int N = 100'000'000;
    size_t PointSize = sizeof(FPoint) * N;
    size_t FloatSize = sizeof(float) * N;
    FPoint* Host_A;
    FPoint* Host_B;
    float* Host_Distance;

    FPoint* Device_A;
    FPoint* Device_B;
    float* Device_Distance;

    int threadsPerBlock = 1024;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    Host_A = (FPoint*)malloc(PointSize);
    Host_B = (FPoint*)malloc(PointSize);
    Host_Distance = (float*)malloc(FloatSize);

    cudaMalloc((void**)&Device_A, PointSize);
    cudaMalloc((void**)&Device_B, PointSize);
    cudaMalloc((void**)&Device_Distance, FloatSize);

    for (int i{ 0 }; i < N; i++)
    {
        Host_A[i].x = static_cast<float>(i);
        Host_A[i].y = static_cast<float>(i + 5);
        Host_A[i].z = static_cast<float>(i + 10);

        Host_B[i].x = static_cast<float>(i * 2);
        Host_B[i].y = static_cast<float>(2 * i + 5);
        Host_B[i].z = static_cast<float>(2 * i + 10);
    }

    cudaEvent_t StartEvent, StopEvent;
    
    cudaEventCreate(&StartEvent);
    cudaEventCreate(&StopEvent);

    cudaEventRecord(StartEvent, 0);

    cudaMemcpy(Device_A, Host_A, PointSize, cudaMemcpyHostToDevice);
    cudaMemcpy(Device_B, Host_B, PointSize, cudaMemcpyHostToDevice);

    cudaEventRecord(StopEvent, 0);
    cudaEventSynchronize(StopEvent);

    float GPUDuration = 0.0f;
    cudaEventElapsedTime(&GPUDuration, StartEvent, StopEvent);

    std::cout << "Total Time to copy to GPU: " << GPUDuration << "ms" << std::endl;

    cudaEventRecord(StartEvent, 0);
    calculateEuclideanDistancekernal<<<blocksPerGrid, threadsPerBlock>>>(Device_A, Device_B, Device_Distance, N);
    cudaEventRecord(StopEvent, 0);
    cudaEventSynchronize(StopEvent); //blocking call

    float GPUExecutionTime = 0.0f;
    cudaEventElapsedTime(&GPUExecutionTime, StartEvent, StopEvent);

    std::cout << "Total Execution Time on GPU: " << GPUExecutionTime << "ms" << std::endl;

    cudaEventRecord(StartEvent, 0);
    cudaMemcpy(Host_Distance, Device_Distance, FloatSize, cudaMemcpyDeviceToHost);
    cudaEventRecord(StopEvent, 0);

    cudaEventSynchronize(StopEvent);

    float GPUToCPUCopyTime = 0.0f;
    cudaEventElapsedTime(&GPUToCPUCopyTime, StartEvent, StopEvent);

    std::cout << "Total time to copy from GPU to CPU: " << GPUToCPUCopyTime << "ms" << std::endl;

    cudaEventDestroy(StartEvent);
    cudaEventDestroy(StopEvent);

    cudaFree(Device_Distance);
    cudaFree(Device_B);
    cudaFree(Device_A);

    free(Host_Distance);
    free(Host_B);
    free(Host_A);
}
