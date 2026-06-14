// Лабораторная №2: умножение матриц через warp intrinsics (warp shuffle)

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <iostream>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <algorithm>

#define WARP 32

#define gpuErrchk(call)                                                        \
    do {                                                                       \
        cudaError_t _err = (call);                                             \
        if (_err != cudaSuccess) {                                             \
            std::cerr << "CUDA error " << cudaGetErrorString(_err)             \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl;   \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

void matMulHost(const float* A, const float* B, float* C, int N)
{
    for (int r = 0; r < N; ++r)
        for (int c = 0; c < N; ++c) {
            float acc = 0.0f;
            for (int i = 0; i < N; ++i)
                acc += A[r * N + i] * B[i * N + c];
            C[r * N + c] = acc;
        }
}

__inline__ __device__ float warpAllReduceSum(float v)
{
    for (int mask = WARP / 2; mask > 0; mask >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    return v;
}

// Один warp вычисляет один элемент C[row, col]
__global__ void matMulWarp(const float* __restrict__ A,
                           const float* __restrict__ B,
                           float* __restrict__ C,
                           int N)
{
    int lane         = threadIdx.x & (WARP - 1);
    int warpInBlock  = threadIdx.x >> 5;
    int warpsPerBlk  = blockDim.x  >> 5;
    int globalWarp   = blockIdx.x * warpsPerBlk + warpInBlock;

    int total = N * N;
    if (globalWarp >= total)
        return;

    int row = globalWarp / N;
    int col = globalWarp % N;

    // каждый lane суммирует свою подпоследовательность общей размерности
    float partial = 0.0f;
    for (int k = lane; k < N; k += WARP)
        partial += A[row * N + k] * B[k * N + col];

    float dot = warpAllReduceSum(partial);

    if (lane == 0)
        C[row * N + col] = dot;
}

int main()
{
    const int N = 1024;
    std::cout << "Matrix size: " << N << "x" << N << std::endl;

    size_t bytes = (size_t)N * N * sizeof(float);

    float* hA = new float[(size_t)N * N];
    float* hB = new float[(size_t)N * N];
    float* hRef = new float[(size_t)N * N];
    float* hOut = new float[(size_t)N * N];

    srand(123);
    for (size_t i = 0; i < (size_t)N * N; ++i) {
        hA[i] = static_cast<float>(rand()) / RAND_MAX;
        hB[i] = static_cast<float>(rand()) / RAND_MAX;
    }

    auto cpuBeg = std::chrono::high_resolution_clock::now();
    matMulHost(hA, hB, hRef, N);
    auto cpuEnd = std::chrono::high_resolution_clock::now();
    double cpuMs = std::chrono::duration<double, std::milli>(cpuEnd - cpuBeg).count();
    std::cout << "CPU time: " << cpuMs << " ms" << std::endl;

    float *dA, *dB, *dC;
    gpuErrchk(cudaMalloc(&dA, bytes));
    gpuErrchk(cudaMalloc(&dB, bytes));
    gpuErrchk(cudaMalloc(&dC, bytes));
    gpuErrchk(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice));

    int threadsPerBlock = 256;   // 8 warp на блок; всего нужно N*N warp
    int warpsPerBlock   = threadsPerBlock / WARP;
    long long warpsNeeded = (long long)N * N;
    int blocks = (int)((warpsNeeded + warpsPerBlock - 1) / warpsPerBlock);

    cudaEvent_t evStart, evStop;
    gpuErrchk(cudaEventCreate(&evStart));
    gpuErrchk(cudaEventCreate(&evStop));

    gpuErrchk(cudaEventRecord(evStart));
    matMulWarp<<<blocks, threadsPerBlock>>>(dA, dB, dC, N);
    gpuErrchk(cudaPeekAtLastError());
    gpuErrchk(cudaEventRecord(evStop));
    gpuErrchk(cudaEventSynchronize(evStop));

    float gpuMs = 0.0f;
    gpuErrchk(cudaEventElapsedTime(&gpuMs, evStart, evStop));
    std::cout << "GPU warp-intrinsics time: " << gpuMs << " ms" << std::endl;

    gpuErrchk(cudaMemcpy(hOut, dC, bytes, cudaMemcpyDeviceToHost));

    float maxErr = 0.0f;
    for (size_t i = 0; i < (size_t)N * N; ++i)
        maxErr = std::max(maxErr, std::fabs(hRef[i] - hOut[i]));

    std::cout << "Max error: " << maxErr << std::endl;
    std::cout << "Speedup CPU/GPU: " << cpuMs / gpuMs << "x" << std::endl;

    delete[] hA;
    delete[] hB;
    delete[] hRef;
    delete[] hOut;
    gpuErrchk(cudaFree(dA));
    gpuErrchk(cudaFree(dB));
    gpuErrchk(cudaFree(dC));
    gpuErrchk(cudaEventDestroy(evStart));
    gpuErrchk(cudaEventDestroy(evStop));

    return 0;
}
