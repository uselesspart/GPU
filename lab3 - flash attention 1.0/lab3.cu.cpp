// Лабораторная №3: Flash Attention 1.0 — O = softmax(Q*K^T / sqrt(D)) * V с онлайн-softmax

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <algorithm>

#define TILE_KV 128   // размер тайла по ключам = число потоков в блоке

#define gpuErrchk(call)                                                        \
    do {                                                                       \
        cudaError_t _err = (call);                                             \
        if (_err != cudaSuccess) {                                             \
            std::cerr << "CUDA error " << cudaGetErrorString(_err)             \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl;   \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)


void attentionHost(const float* Q, const float* K, const float* V,
                   float* O, int N, int D)
{
    std::vector<float> score(N);
    float scale = 1.0f / std::sqrt((float)D);

    for (int i = 0; i < N; ++i) {
        float rowMax = -INFINITY;
        for (int j = 0; j < N; ++j) {
            float s = 0.0f;
            for (int d = 0; d < D; ++d)
                s += Q[i * D + d] * K[j * D + d];
            s *= scale;
            score[j] = s;
            rowMax = std::max(rowMax, s);
        }

        float sum = 0.0f;
        for (int j = 0; j < N; ++j) {
            score[j] = std::exp(score[j] - rowMax);
            sum += score[j];
        }

        for (int d = 0; d < D; ++d) {
            float acc = 0.0f;
            for (int j = 0; j < N; ++j)
                acc += score[j] * V[j * D + d];
            O[i * D + d] = acc / sum;
        }
    }
}

// Один блок обрабатывает одну строку запроса; поток tid владеет измерением tid (D <= TILE_KV)
__global__ void flashAttention(const float* __restrict__ Q,
                               const float* __restrict__ K,
                               const float* __restrict__ V,
                               float* __restrict__ O,
                               int N, int D)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;

    __shared__ float sScore[TILE_KV];   
    __shared__ float sRed[TILE_KV];     

    const float scale = rsqrtf((float)D);

    float runMax = -INFINITY;
    float runSum = 0.0f;
    float acc = 0.0f;

    for (int kv0 = 0; kv0 < N; kv0 += TILE_KV) {
        int col = kv0 + tid;

        float s = -INFINITY;
        if (col < N) {
            float dot = 0.0f;
            for (int d = 0; d < D; ++d)
                dot += Q[row * D + d] * K[col * D + d];
            s = dot * scale;
        }
        sScore[tid] = s;
        __syncthreads();

        sRed[tid] = s;
        __syncthreads();
        for (int stride = TILE_KV / 2; stride > 0; stride >>= 1) {
            if (tid < stride)
                sRed[tid] = fmaxf(sRed[tid], sRed[tid + stride]);
            __syncthreads();
        }
        float tileMax = sRed[0];
        __syncthreads();

        float newMax = fmaxf(runMax, tileMax);
        float alpha  = __expf(runMax - newMax);

        float p = (col < N) ? __expf(sScore[tid] - newMax) : 0.0f;
        sRed[tid] = p;
        __syncthreads();
        for (int stride = TILE_KV / 2; stride > 0; stride >>= 1) {
            if (tid < stride)
                sRed[tid] += sRed[tid + stride];
            __syncthreads();
        }
        float tileSum = sRed[0];
        __syncthreads();

        sScore[tid] = p;  
        __syncthreads();

        runSum = alpha * runSum + tileSum;

        if (tid < D) {
            float local = 0.0f;
            for (int j = 0; j < TILE_KV && (kv0 + j) < N; ++j)
                local += sScore[j] * V[(kv0 + j) * D + tid];
            acc = alpha * acc + local;
        }

        runMax = newMax;
        __syncthreads();
    }

    if (tid < D)
        O[row * D + tid] = acc / runSum;
}

int main()
{
    const int N = 1024;   
    const int D = 64;     

    std::cout << "Sequence length: " << N << ", embedding dim: " << D << std::endl;

    size_t bytes = (size_t)N * D * sizeof(float);

    float* hQ = new float[(size_t)N * D];
    float* hK = new float[(size_t)N * D];
    float* hV = new float[(size_t)N * D];
    float* hRef = new float[(size_t)N * D];
    float* hOut = new float[(size_t)N * D];

    srand(123);
    for (size_t i = 0; i < (size_t)N * D; ++i) {
        hQ[i] = static_cast<float>(rand()) / RAND_MAX;
        hK[i] = static_cast<float>(rand()) / RAND_MAX;
        hV[i] = static_cast<float>(rand()) / RAND_MAX;
    }

    auto cpuBeg = std::chrono::high_resolution_clock::now();
    attentionHost(hQ, hK, hV, hRef, N, D);
    auto cpuEnd = std::chrono::high_resolution_clock::now();
    double cpuMs = std::chrono::duration<double, std::milli>(cpuEnd - cpuBeg).count();
    std::cout << "CPU time: " << cpuMs << " ms" << std::endl;

    float *dQ, *dK, *dV, *dO;
    gpuErrchk(cudaMalloc(&dQ, bytes));
    gpuErrchk(cudaMalloc(&dK, bytes));
    gpuErrchk(cudaMalloc(&dV, bytes));
    gpuErrchk(cudaMalloc(&dO, bytes));
    gpuErrchk(cudaMemcpy(dQ, hQ, bytes, cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(dK, hK, bytes, cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(dV, hV, bytes, cudaMemcpyHostToDevice));

    cudaEvent_t evStart, evStop;
    gpuErrchk(cudaEventCreate(&evStart));
    gpuErrchk(cudaEventCreate(&evStop));

    gpuErrchk(cudaEventRecord(evStart));
    flashAttention<<<N, TILE_KV>>>(dQ, dK, dV, dO, N, D);
    gpuErrchk(cudaPeekAtLastError());
    gpuErrchk(cudaEventRecord(evStop));
    gpuErrchk(cudaEventSynchronize(evStop));

    float gpuMs = 0.0f;
    gpuErrchk(cudaEventElapsedTime(&gpuMs, evStart, evStop));
    std::cout << "GPU Flash Attention time: " << gpuMs << " ms" << std::endl;

    gpuErrchk(cudaMemcpy(hOut, dO, bytes, cudaMemcpyDeviceToHost));

    float maxErr = 0.0f;
    for (size_t i = 0; i < (size_t)N * D; ++i)
        maxErr = std::max(maxErr, std::fabs(hRef[i] - hOut[i]));

    std::cout << "Max error: " << maxErr << std::endl;
    std::cout << "Speedup CPU/GPU: " << cpuMs / gpuMs << "x" << std::endl;

    delete[] hQ;
    delete[] hK;
    delete[] hV;
    delete[] hRef;
    delete[] hOut;
    gpuErrchk(cudaFree(dQ));
    gpuErrchk(cudaFree(dK));
    gpuErrchk(cudaFree(dV));
    gpuErrchk(cudaFree(dO));
    gpuErrchk(cudaEventDestroy(evStart));
    gpuErrchk(cudaEventDestroy(evStop));

    return 0;
}
