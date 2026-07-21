#include "Ch7.h"
#include <iostream>
#include <chrono>

#define T 0.25
#define TILE 16

#define BLOCK_SIZE 256

#define SIZE_MB(x) (long(x) * 1024 * 1024)  // Convert MB to bytes

__global__ void MatrixMultiplicationKernal(const float* A, const float* B, float* C, int n)
{
	__shared__ float Asub[TILE][TILE];
	__shared__ float Bsub[TILE][TILE];
	int tx = threadIdx.x;
	int ty = threadIdx.y;
	int row = ty + blockIdx.y * blockDim.y;
	int col = tx + blockIdx.x * blockDim.x;
	float sum = 0.0f;
	for (int i = 0; i < (n + blockDim.x - 1) / blockDim.x; i++)
	{
		if (row < n && (i * blockDim.x + tx) < n)
			Asub[ty][tx] = A[row * n + i * blockDim.x + tx];
		else
			Asub[ty][tx] = 0.0f;

		if (col < n && (i * blockDim.y + ty) < n)
			Bsub[ty][tx] = B[(i * blockDim.y + ty) * n + col];
		else
			Bsub[ty][tx] = 0.0f;
		__syncthreads();

		#pragma unroll
		for (int k = 0; k < blockDim.x; k++) {
			sum = fmaf(Asub[ty][k], Bsub[k][tx], sum);
		}
		__syncthreads();
	}
	if (row < n && col < n)
		C[row * n + col] = sum;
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

__global__ void vectorMatrixMulKernal(float* DeviceVec, float* DeviceMat, float* DeviceRes, int rows, int cols)
{
	int row = threadIdx.x + blockIdx.x * blockDim.x;
	if (row < rows)
	{
		float sum = 0.0f;
		for (int col = 0; col < cols; ++col)
		{
			sum += DeviceMat[row * cols + col] * DeviceVec[col];
		}
		DeviceRes[row] = sum;
	}
}

void DispatchMultiplicationCalculation()
{
	int N = 4000;
	size_t Size = sizeof(float) * (N * N);
	float *Host_MatA = nullptr;
	float *Host_MatB = nullptr;
	float *Host_MatC = nullptr;

	float *Device_MatA = nullptr;
	float *Device_MatB = nullptr;
	float *Device_MatC = nullptr;

	Host_MatA = (float*)malloc(Size);
	Host_MatB = (float*)malloc(Size);
	Host_MatC = (float*)malloc(Size);

	cudaMalloc((void**)&Device_MatA, Size);
	cudaMalloc((void**)&Device_MatB, Size);
	cudaMalloc((void**)&Device_MatC, Size);

	for (int i{ 0 }; i < N; i++)
	{
		Host_MatA[i] = (float)i;
		Host_MatB[i] = (float)i * 2;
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
	MatrixMultiplicationKernal<<<GridDim, BlockDim>>>(Device_MatA, Device_MatB, Device_MatC, N);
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

void VRamBandWidthTest()
{
	cudaDeviceProp prop;
	cudaGetDeviceProperties(&prop, 0);
	int memClockMHz = prop.memoryClockRate / 1000;
	int busWidth = prop.memoryBusWidth;
	float bandwidthInBytes = memClockMHz * busWidth / 8;
	float bandWidthInGB = bandwidthInBytes / 1000;
	float bandwidthGBs = 2 * bandWidthInGB;
	std::cout << "Mem Clock Speed: " << memClockMHz << " MHz\n";
	std::cout << "Mem bus Width: " << busWidth << " Bits\n";
	std::cout << "Estimated Mem Bandwidth: " << bandwidthGBs << " GB/s\n";

}

void MeasureMemcpyBandWidth(long dataSize)
{
    float *h_data, *d_data;
    cudaMallocHost(&h_data, dataSize);
    cudaMalloc(&d_data, dataSize);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    cudaMemcpyAsync(d_data, h_data, dataSize, cudaMemcpyHostToDevice);
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    float bandwidth = (dataSize / (milliseconds / 1000.0)) / (1024.0 * 1024.0 * 1024.0);

    std::cout << "Data Size: " << dataSize / (1024 * 1024) << " MB, Time: " << milliseconds << " ms, Bandwidth: " << bandwidth << " GB/s\n";


	cudaEventDestroy(start);
	cudaEventDestroy(stop);
    cudaFreeHost(h_data);
    cudaFree(d_data);
}

void TestBandWidth()
{
   std::cout << "Testing different transfer sizes:\n";
   MeasureMemcpyBandWidth(SIZE_MB(1));
   MeasureMemcpyBandWidth(SIZE_MB(10));
   MeasureMemcpyBandWidth(SIZE_MB(20));
   MeasureMemcpyBandWidth(SIZE_MB(30));
   MeasureMemcpyBandWidth(SIZE_MB(32));
   MeasureMemcpyBandWidth(SIZE_MB(40));
   MeasureMemcpyBandWidth(SIZE_MB(50));
   MeasureMemcpyBandWidth(SIZE_MB(100));
   MeasureMemcpyBandWidth(SIZE_MB(200));
   MeasureMemcpyBandWidth(SIZE_MB(300));
   MeasureMemcpyBandWidth(SIZE_MB(400));
   MeasureMemcpyBandWidth(SIZE_MB(500));
   MeasureMemcpyBandWidth(SIZE_MB(600));
   MeasureMemcpyBandWidth(SIZE_MB(700));
   MeasureMemcpyBandWidth(SIZE_MB(800));
   MeasureMemcpyBandWidth(SIZE_MB(900));
   MeasureMemcpyBandWidth(SIZE_MB(1024)); // 1GB
}

void DispatchVectorMatrixMulKernal()
{
	int rows = 16'380;
	int cols = 16'380;
	int chunkSize = 1638;

	float* Host_Vec = (float*)malloc(rows * sizeof(float));
	float* Host_Res_CPU = (float*)malloc(rows * sizeof(float));
	float* Host_Mat_Pinned, *Host_Res_Pinned_GPU;

	cudaMallocHost(&Host_Mat_Pinned, rows * cols * sizeof(float));
	cudaMallocHost(&Host_Res_Pinned_GPU, rows * sizeof(float));

	float *Device_Vec, *Device_Mat1, *Device_Mat2, *Device_Res1, *Device_Res2;
	cudaMalloc(&Device_Vec, rows * sizeof(float));
	cudaMalloc(&Device_Mat1, chunkSize * cols * sizeof(float));
	cudaMalloc(&Device_Mat2, chunkSize * cols * sizeof(float));
	cudaMalloc(&Device_Res1, chunkSize * sizeof(float));
	cudaMalloc(&Device_Res2, chunkSize * sizeof(float));

	cudaStream_t stream1, stream2;
	cudaStreamCreate(&stream1);
	cudaStreamCreate(&stream2);

	int blocks = (chunkSize + BLOCK_SIZE) / BLOCK_SIZE;
	for (int i{ 0 }; i < rows; i += chunkSize * 2)
	{
		cudaMemcpyAsync(Device_Mat1, Host_Mat_Pinned + i * cols, chunkSize * cols * sizeof(float), cudaMemcpyHostToDevice, stream1);
		vectorMatrixMulKernal<<<blocks, BLOCK_SIZE, 0, stream1>>>(Device_Vec, Device_Mat1, Device_Res1, chunkSize, cols);
		cudaMemcpyAsync(Host_Res_Pinned_GPU + i, Device_Res1, chunkSize * sizeof(float), cudaMemcpyDeviceToHost, stream1);

		cudaMemcpyAsync(Device_Mat2, Host_Mat_Pinned + (i + chunkSize) * cols, chunkSize * cols * sizeof(float), cudaMemcpyHostToDevice, stream2);
		vectorMatrixMulKernal<<<blocks, BLOCK_SIZE, 0, stream2>>>(Device_Vec, Device_Mat2, Device_Res2, chunkSize, cols);
		cudaMemcpyAsync(Host_Res_Pinned_GPU + i + chunkSize, Device_Res2, chunkSize * sizeof(float), cudaMemcpyDeviceToHost, stream2);
	}

	cudaStreamSynchronize(stream1);
	cudaStreamSynchronize(stream2);

	cudaStreamDestroy(stream1);
	cudaStreamDestroy(stream2);

	cudaFree(Device_Res2);
	cudaFree(Device_Res1);
	cudaFree(Device_Mat2);
	cudaFree(Device_Mat1);
	cudaFree(Device_Vec);

	cudaFreeHost(Host_Res_Pinned_GPU);
	cudaFreeHost(Host_Mat_Pinned);

	free(Host_Res_CPU);
	free(Host_Vec);
}
