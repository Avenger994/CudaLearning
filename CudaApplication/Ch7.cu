#include "Ch7.h"
#include <iostream>
#include <chrono>

#define T 0.25

__global__ void MatrixMultiplicationKernal(double* A, double* B, double* C, int Width)
{
	int row = threadIdx.y + blockIdx.y * blockDim.y;
	int col = threadIdx.x + blockIdx.x * blockDim.x;

	if (row > Width && col > Width)
	{
		return;
	}

	double value = 0;
	for (int k = 0; k < Width; k++)
	{
		value += A[row * Width + k] * B[k * Width + col];
	}

	C[row * Width + col] = value;
}

__global__ void TrapezoidalKernal(double *Speeds, double *Result, int n)
{
	extern __shared__ double sharedData[];
	int tid = threadIdx.x;
	int i = threadIdx.x + blockIdx.x * blockDim.x;

	double localDistance = 0.0;
	if (i < n - 1)
	{
		localDistance = 0.5 * (Speeds[i] + Speeds[i + 1]) * T;
	}

	sharedData[tid] = localDistance;
	__syncthreads();

	for (int s = blockDim.x/2; s > 0; s /= 2)
	{
		if (tid < s)
		{
			sharedData[tid] += sharedData[tid + s];
		}

		__syncthreads();
	}

	if (tid == 0)
	{
		Result[blockIdx.x] = sharedData[0];
	}
}

__global__ void OddEvenSortKernal(double *arr, int size, bool *swapped, bool isOddPhase)
{
	int idx = threadIdx.x + blockIdx.x * blockDim.x;
	int i = isOddPhase ? 2 * idx + 1 : 2 * idx;

	if (i > size - 1)
		return;

	if (arr[i] > arr[i + 1])
	{
		double temp = arr[i];
		arr[i] = arr[i + 1];
		arr[i + 1] = temp;
		*swapped = true;
	}
}

void DispatchMultiplicationCalculation()
{
	int N = 4000;
	size_t Size = sizeof(double) * (N * N);
	double *Host_MatA = nullptr;
	double *Host_MatB = nullptr;
	double *Host_MatC = nullptr;

	double *Device_MatA = nullptr;
	double *Device_MatB = nullptr;
	double *Device_MatC = nullptr;

	Host_MatA = (double*)malloc(Size);
	Host_MatB = (double*)malloc(Size);
	Host_MatC = (double*)malloc(Size);

	cudaMalloc((void**)&Device_MatA, Size);
	cudaMalloc((void**)&Device_MatB, Size);
	cudaMalloc((void**)&Device_MatC, Size);

	for (int i{ 0 }; i < N; i++)
	{
		Host_MatA[i] = i;
		Host_MatB[i] = i * 2;
	}

	cudaEvent_t Start, Stop;
	cudaEventCreate(&Start);
	cudaEventCreate(&Stop);

	cudaEventRecord(Start, 0);
	cudaMemcpy(Device_MatA, Host_MatA, Size, cudaMemcpyHostToDevice);
	cudaMemcpy(Device_MatB, Host_MatB, Size, cudaMemcpyHostToDevice);
	cudaEventRecord(Stop, 0);
	cudaEventSynchronize(Stop); //blocks cpu till all operations has been completed this this event in the stream

	float GPUCopyTime = 0.0f;
	cudaEventElapsedTime(&GPUCopyTime, Start, Stop);
	std::cout << "Host to Device Cpy Time: " << GPUCopyTime << "ms" << std::endl;

	cudaEventRecord(Start, 0);

	dim3 BlockDim(16, 16);
	dim3 GridDim((N + BlockDim.x - 1)/BlockDim.x, (N + BlockDim.y - 1) / BlockDim.y);
	MatrixMultiplicationKernal <<<GridDim, BlockDim >>>(Device_MatA, Device_MatB, Device_MatC, N);
	cudaEventRecord(Stop, 0);
	cudaEventSynchronize(Stop);

	float GPUKernalTime = 0.0f;
	cudaEventElapsedTime(&GPUKernalTime, Start, Stop);
	std::cout << "Device Execution Time: " << GPUKernalTime << "ms" << std::endl;
	
	cudaEventRecord(Start, 0);
	cudaMemcpy(Host_MatC, Device_MatC, Size, cudaMemcpyDeviceToHost);
	cudaEventRecord(Stop, 0);
	cudaEventSynchronize(Stop);

	float GPUReadBackTime = 0.0f;
	cudaEventElapsedTime(&GPUReadBackTime, Start, Stop);
	std::cout << "Device to Host Cpy Time: " << GPUReadBackTime << "ms" << std::endl;

	cudaEventDestroy(Start);
	cudaEventDestroy(Stop);

	cudaFree(Device_MatC);
	cudaFree(Device_MatB);
	cudaFree(Device_MatA);
	free(Host_MatC);
	free(Host_MatB);
	free(Host_MatA);
}

void DispatchtrapezoidalKernal()
{
	int N = 1'000'000;
	int blockSize = 256 * 1;
	int gridSize = (N + blockSize - 1) / blockSize;
	size_t ByteCount = sizeof(double) * N;
	size_t ByteResult = sizeof(double) * gridSize;
	double *Device_Speed{ nullptr }, *Device_PartialResults{nullptr};
	double *Host_Speed{ nullptr }, *Host_Result{nullptr};
	double ReducedResult = 0.0f;

	Host_Speed = (double*)malloc(ByteCount);
	Host_Result = (double*)malloc(ByteResult);

	cudaEvent_t Start, Stop;
	cudaEventCreate(&Start);
	cudaEventCreate(&Stop);


	cudaMalloc((void**)&Device_Speed, ByteCount);
	cudaMalloc((void**)&Device_PartialResults, ByteResult);

	for (int s = 0; s < N; s++)
	{
		Host_Speed[s] = (double)rand()/std::max((double)s, 1.0);
	}

	cudaEventRecord(Start, 0);
	cudaMemcpy(Device_Speed, Host_Speed, ByteCount, cudaMemcpyHostToDevice);
	cudaEventRecord(Stop, 0);
	cudaEventSynchronize(Stop);

	float GPUCopyTime = 0.0f;
	cudaEventElapsedTime(&GPUCopyTime, Start, Stop);
	std::cout << "Host to Device Cpy Time: " << GPUCopyTime << "ms" << std::endl;

	cudaEventRecord(Start, 0);
	TrapezoidalKernal<<<gridSize, blockSize, blockSize * sizeof(double)>>>(Device_Speed, Device_PartialResults, N);
	cudaEventRecord(Stop, 0);
	cudaEventSynchronize(Stop);

	float GPUKernalTime = 0.0f;
	cudaEventElapsedTime(&GPUKernalTime, Start, Stop);
	std::cout << "Device Execution Time: " << GPUKernalTime << "ms" << std::endl;

	cudaEventRecord(Start, 0);
	cudaMemcpy(Host_Result, Device_PartialResults, ByteResult, cudaMemcpyDeviceToHost);
	cudaEventRecord(Stop, 0);
	cudaEventSynchronize(Stop);

	float GPUReadBackTime = 0.0f;
	cudaEventElapsedTime(&GPUReadBackTime, Start, Stop);
	std::cout << "Device to Host Cpy Time: " << GPUReadBackTime << "ms" << std::endl;


	for (int i = 0; i < gridSize; i++)
	{
		ReducedResult += Host_Result[i];
	}

	std::cout << "Reduced Result: " << ReducedResult << std::endl;

	cudaFree(Device_Speed);
	cudaFree(Device_PartialResults);
	free(Host_Speed);
	free(Host_Result);
	cudaEventDestroy(Start);
	cudaEventDestroy(Stop);
}

void DispatchOddEvenSort()
{
	int N = 10;
	size_t Size = sizeof(double) * N;
	double* arr_Ptr = (double*)malloc(Size);

	for (int i{0}; i < N; i++)
	{
		arr_Ptr[i] = (double)rand();
	}

	OddEvenGPU(arr_Ptr, N);

	for (int i{ 0 }; i < N; i++)
	{
		std::cout << i << ". " << arr_Ptr[i] << std::endl;
	}

	free(arr_Ptr);
}

void OddEvenGPU(double* Host_arr, int Count)
{
	double *Device_arr{ nullptr };
	bool* Device_swapped{ nullptr };
	bool Host_swapped{ false };
	int threads = 256;
	int blocks = (Count + threads - 1) / threads;
	float TotalGPUExecutionTime{0.0f};

	cudaMalloc((void**)&Device_arr, sizeof(double) * Count);
	cudaMalloc((void**)&Device_swapped, sizeof(bool));

	cudaMemcpy(Device_arr, Host_arr, (sizeof(double) * Count), cudaMemcpyHostToDevice);

	cudaEvent_t Start, End;
	cudaEventCreate(&Start);
	cudaEventCreate(&End);

	do {
		Host_swapped = false;
		cudaMemcpy(Device_swapped, &Host_swapped, sizeof(bool),	cudaMemcpyHostToDevice);

		cudaEventRecord(Start);
		OddEvenSortKernal<<<blocks, threads>>>(Device_arr, Count, Device_swapped, true);
		cudaEventRecord(End);

		cudaDeviceSynchronize();

		float GPUEven = 0.0f;
		cudaEventElapsedTime(&GPUEven, Start, End);
		TotalGPUExecutionTime += GPUEven;

		cudaEventRecord(Start);
		OddEvenSortKernal<<<blocks, threads>>>(Device_arr, Count, Device_swapped, false);
		cudaEventRecord(End);
		cudaDeviceSynchronize();

		float GPUOdd = 0.0f;
		cudaEventElapsedTime(&GPUOdd, Start, End);
		TotalGPUExecutionTime += GPUOdd;

		cudaMemcpy(&Host_swapped, Device_swapped, sizeof(bool), cudaMemcpyDeviceToHost);
	} while (Host_swapped);
	
	cudaMemcpy(Host_arr, Device_arr, Count * sizeof(double), cudaMemcpyDeviceToHost);

	std::cout << "Total GPU Time: " << TotalGPUExecutionTime << "ms" << std::endl;

	cudaEventDestroy(Start);
	cudaEventDestroy(End);

	cudaFree(Device_arr);
	cudaFree(Device_swapped);
}
