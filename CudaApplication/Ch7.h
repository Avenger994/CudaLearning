#pragma once

#ifndef _CUDA
#define _CUDA

#include <cuda_runtime.h>

#endif // _CUDA

//from book it's chapter 7 and 8


//cudaEventCreate() is used to create an event which can be used to synchronization of kernals dispatched in different streams
//cudaEventBlockingSync flag is a blocking call for the CPU until the event has been concluded
//cudaEventDisableEvent is just to say this event will exclusively be used for Synchronization
//It is Critical to free an Event when it has been used with cudaEventDestroy()

//calling cudaEventRecord captures the Current GPU time.
//To measure the time between two events we use cudaEventElapsedTime

//cudaEventSynchronize is a blocking call, it is used to block the cpu to move forward until all the operation in the stream are completed until the given event

void DispatchMultiplicationCalculation();

void DispatchtrapezoidalKernal();

void DispatchOddEvenSort();

void OddEvenGPU(double* Host_arr, int Count);

void VRamBandWidthTest();

void MeasureMemcpyBandWidth(long dataSize);

void TestBandWidth();

void DispatchVectorMatrixMulKernal();
