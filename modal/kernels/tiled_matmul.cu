#include <cuda_runtime.h>
#include <stdio.h>

#define N 1024
#define TILE 32

__global__ void tiled_matmul(float* A, float* B, float* C, int n) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float sum = 0.0f;

    for (int t = 0; t < n / TILE; t++) {
        // Cooperative load: each thread fetches one element into shared mem.
        As[threadIdx.y][threadIdx.x] = A[row * n + (t * TILE + threadIdx.x)];
        Bs[threadIdx.y][threadIdx.x] = B[(t * TILE + threadIdx.y) * n + col];

        // Wait until every thread has written its slot before anyone reads.
        __syncthreads();

        // Accumulate dot product from fast shared memory — zero HBM traffic.
        for (int k = 0; k < TILE; k++) {
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }

        // Wait until every thread is done reading before the next tile
        // overwrites shared memory.
        __syncthreads();
    }

    C[row * n + col] = sum;
}

int main() {
    float *A, *B, *C;
    size_t bytes = N * N * sizeof(float);
    cudaMalloc(&A, bytes);
    cudaMalloc(&B, bytes);
    cudaMalloc(&C, bytes);

    dim3 block(TILE, TILE);
    dim3 grid(N / TILE, N / TILE);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    tiled_matmul<<<grid, block>>>(A, B, C, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    printf("Time: %f ms\n", ms);

    // TFLOP/s: 2*N^3 FLOPs / time in seconds
    double flops = 2.0 * N * N * N;
    double tflops = (flops / (ms / 1000.0)) / 1e12;
    printf("TFLOP/s: %.3f\n", tflops);
    printf("A100 FP32 peak: 19.5 TFLOP/s\n");
    printf("Fraction of peak: %.1f%%\n", tflops / 19.5 * 100.0);

    cudaFree(A);
    cudaFree(B);
    cudaFree(C);

    return 0;
}
