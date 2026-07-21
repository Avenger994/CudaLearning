#pragma once

#define CUDA_API __declspec(dllexport)
#define C_TYPE extern "C"

typedef void (*VectorAddFunc)(int*, int*, int*, int);

C_TYPE CUDA_API void VectorAdd(int* a, int* b, int* c, int N);

