#include "Details.h"


void PrintDetals()
{
    cudaDeviceProp DeviceProp;
    int dev = 0;

    cudaGetDeviceProperties(&DeviceProp, dev);
    std::cout << "Device " << dev << ": " << DeviceProp.name << std::endl;

    std::cout << "CUDA Copability Major/Minor Version number: " << DeviceProp.major << "." << DeviceProp.minor << std::endl;

    std::cout << "Total Amount of shared memory per block: " << DeviceProp.sharedMemPerBlock << " bytes" << std::endl;

    std::cout << "Maximum number of threads per block: " << DeviceProp.maxThreadsPerBlock << std::endl;

}