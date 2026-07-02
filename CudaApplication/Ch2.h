#pragma once

#ifndef _CUDA
#define _CUDA

#include <cuda_runtime.h>

#endif // _CUDA

struct FPoint
{
	float x;
	float y;
	float z;
};

void DispatchPrimeKernal();

void DispatchVectors();

void DispatchEucideanDistance();
