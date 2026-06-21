#include <cuda_runtime.h>
#include <stdio.h>

#define N 1024

// Naive matmul: one thread computes one C[row][col].
// Slow on purpose - baseline to beat with tiling later.
__global__ void naive_matmul(float* A, float* B, float* C, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < n && col < n) {
        float sum = 0.0f;
        for (int k = 0; k < n; k++) {
            sum += A[row * n + k] * B[k * n + col];
        }
        C[row * n + col] = sum;
    }
}

int main() {
    float *A, *B, *C;
    size_t bytes = N * N * sizeof(float);
    cudaMalloc(&A, bytes);
    cudaMalloc(&B, bytes);
    cudaMalloc(&C, bytes);

    dim3 block(32, 32);
    dim3 grid(N / 32, N / 32);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    naive_matmul<<<grid, block>>>(A, B, C, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    printf("Time: %f ms\n", ms);

    cudaFree(A);
    cudaFree(B);
    cudaFree(C);

    return 0;
}
