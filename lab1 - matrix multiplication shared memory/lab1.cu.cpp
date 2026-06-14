// Лабораторная №1: умножение матриц через разделяемую память (tiling)

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <iostream>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <algorithm>

#define TILE 32   // ширина warp: коалесцированный доступ к глобальной памяти

#define gpuErrchk(call)                                                        \
    do {                                                                       \
        cudaError_t _err = (call);                                             \
        if (_err != cudaSuccess) {                                             \
            std::cerr << "CUDA error " << cudaGetErrorString(_err)             \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl;   \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

void matMulHost(const float* A, const float* B, float* C, int M, int K, int N)
{
    for (int r = 0; r < M; ++r) {
        for (int c = 0; c < N; ++c) {
            float acc = 0.0f;
            for (int i = 0; i < K; ++i)
                acc += A[r * K + i] * B[i * N + c];
            C[r * N + c] = acc;
        }
    }
}

__global__ void matMulTiled(const float* __restrict__ A,
                            const float* __restrict__ B,
                            float* __restrict__ C,
                            int M, int K, int N)
{
    // +1 столбец паддинга разводит банки при транспонированном доступе к Bsub
    __shared__ float Asub[TILE][TILE + 1];
    __shared__ float Bsub[TILE][TILE + 1];

    int lx = threadIdx.x;
    int ly = threadIdx.y;
    int globalRow = blockIdx.y * TILE + ly;
    int globalCol = blockIdx.x * TILE + lx;

    float acc = 0.0f;
    int phases = (K + TILE - 1) / TILE;

    for (int p = 0; p < phases; ++p) {
        int aCol = p * TILE + lx;
        int bRow = p * TILE + ly;

        // вне границ матрицы дозагружаем нулями
        Asub[ly][lx] = (globalRow < M && aCol < K) ? A[globalRow * K + aCol] : 0.0f;
        Bsub[ly][lx] = (bRow < K && globalCol < N) ? B[bRow * N + globalCol] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int t = 0; t < TILE; ++t)
            acc += Asub[ly][t] * Bsub[t][lx];

        __syncthreads();
    }

    if (globalRow < M && globalCol < N)
        C[globalRow * N + globalCol] = acc;
}

int main()
{
    const int M = 600, K = 500, N = 700;

    std::cout << "A[" << M << "x" << K << "] * B[" << K << "x" << N
              << "] = C[" << M << "x" << N << "]" << std::endl;

    size_t bytesA = (size_t)M * K * sizeof(float);
    size_t bytesB = (size_t)K * N * sizeof(float);
    size_t bytesC = (size_t)M * N * sizeof(float);

    float* hA = new float[(size_t)M * K];
    float* hB = new float[(size_t)K * N];
    float* hRef = new float[(size_t)M * N];
    float* hOut = new float[(size_t)M * N];

    srand(123);
    for (size_t i = 0; i < (size_t)M * K; ++i)
        hA[i] = static_cast<float>(rand()) / RAND_MAX;
    for (size_t i = 0; i < (size_t)K * N; ++i)
        hB[i] = static_cast<float>(rand()) / RAND_MAX;

    auto cpuBeg = std::chrono::high_resolution_clock::now();
    matMulHost(hA, hB, hRef, M, K, N);
    auto cpuEnd = std::chrono::high_resolution_clock::now();
    double cpuMs = std::chrono::duration<double, std::milli>(cpuEnd - cpuBeg).count();
    std::cout << "CPU time: " << cpuMs << " ms" << std::endl;

    float *dA, *dB, *dC;
    gpuErrchk(cudaMalloc(&dA, bytesA));
    gpuErrchk(cudaMalloc(&dB, bytesB));
    gpuErrchk(cudaMalloc(&dC, bytesC));
    gpuErrchk(cudaMemcpy(dA, hA, bytesA, cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(dB, hB, bytesB, cudaMemcpyHostToDevice));

    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);

    cudaEvent_t evStart, evStop;
    gpuErrchk(cudaEventCreate(&evStart));
    gpuErrchk(cudaEventCreate(&evStop));

    gpuErrchk(cudaEventRecord(evStart));
    matMulTiled<<<grid, block>>>(dA, dB, dC, M, K, N);
    gpuErrchk(cudaPeekAtLastError());
    gpuErrchk(cudaEventRecord(evStop));
    gpuErrchk(cudaEventSynchronize(evStop));

    float gpuMs = 0.0f;
    gpuErrchk(cudaEventElapsedTime(&gpuMs, evStart, evStop));
    std::cout << "GPU shared-memory time: " << gpuMs << " ms" << std::endl;

    gpuErrchk(cudaMemcpy(hOut, dC, bytesC, cudaMemcpyDeviceToHost));

    float maxErr = 0.0f;
    for (size_t i = 0; i < (size_t)M * N; ++i)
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
