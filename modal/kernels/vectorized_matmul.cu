#include <cuda_runtime.h>
#include <stdio.h>

#define N    1024
#define BM   64    // block output tile: rows
#define BN   64    // block output tile: cols
#define BK   16    // inner dimension tile width
#define TM   4     // per-thread output tile: rows
#define TN   4     // per-thread output tile: cols

// Block: (BN/TN) x (BM/TM) = 16x16 = 256 threads.
// Each thread computes TM*TN = 16 output elements.
// Each thread loads exactly 1 float4 for As and 1 float4 for Bs per tile step.
// Total per tile: 256 * 4 = 1024 floats = BM*BK = BK*BN. ✓

__global__ void vectorized_matmul(float* A, float* B, float* C, int n) {
    // Shared memory tiles.
    __shared__ float As[BM][BK];  // 64 x 16 = 1024 floats = 4 KB
    __shared__ float Bs[BK][BN];  // 16 x 64 = 1024 floats = 4 KB

    int tx = threadIdx.x;  // 0..BN/TN-1 = 0..15
    int ty = threadIdx.y;  // 0..BM/TM-1 = 0..15

    // Linear thread index in block (0..255), used to map threads to tile elements.
    int tid = ty * (BN / TN) + tx;

    // --- Float4 load mapping ---
    // As is BM x BK = 64 x 16 = 1024 floats = 256 float4s.
    // Each thread loads 1 float4: row = tid / (BK/4), kcol = (tid % (BK/4)) * 4.
    int a_load_row = tid / (BK / 4);       // 0..BM-1 = 0..63
    int a_load_k   = (tid % (BK / 4)) * 4; // 0, 4, 8, 12  (within BK=16)

    // Bs is BK x BN = 16 x 64 = 1024 floats = 256 float4s.
    // Each thread loads 1 float4: row = tid / (BN/4), col = (tid % (BN/4)) * 4.
    int b_load_k   = tid / (BN / 4);       // 0..BK-1 = 0..15
    int b_load_col = (tid % (BN / 4)) * 4; // 0, 4, 8, ..., 60  (within BN=64)

    // Per-thread accumulator for TM x TN = 4x4 outputs.
    float sum[TM][TN] = {};

    // Global output origin for this thread.
    int out_row = blockIdx.y * BM + ty * TM;
    int out_col = blockIdx.x * BN + tx * TN;

    for (int t = 0; t < n / BK; t++) {
        // --- Vectorized load of As ---
        // Each thread fetches 4 consecutive K elements for its assigned A row.
        float4 a4 = reinterpret_cast<const float4*>(
            &A[(blockIdx.y * BM + a_load_row) * n + t * BK + a_load_k]
        )[0];
        As[a_load_row][a_load_k + 0] = a4.x;
        As[a_load_row][a_load_k + 1] = a4.y;
        As[a_load_row][a_load_k + 2] = a4.z;
        As[a_load_row][a_load_k + 3] = a4.w;

        // --- Vectorized load of Bs ---
        // Each thread fetches 4 consecutive N elements for its assigned B row.
        float4 b4 = reinterpret_cast<const float4*>(
            &B[(t * BK + b_load_k) * n + blockIdx.x * BN + b_load_col]
        )[0];
        Bs[b_load_k][b_load_col + 0] = b4.x;
        Bs[b_load_k][b_load_col + 1] = b4.y;
        Bs[b_load_k][b_load_col + 2] = b4.z;
        Bs[b_load_k][b_load_col + 3] = b4.w;

        __syncthreads();

        // --- Register-tiled compute: TM x TN = 4x4 outputs ---
        // Load a column of As into registers first to avoid re-reading smem.
        for (int k = 0; k < BK; k++) {
            float a_reg[TM];
            for (int m = 0; m < TM; m++) {
                a_reg[m] = As[ty * TM + m][k];
            }
            for (int m = 0; m < TM; m++) {
                for (int nn = 0; nn < TN; nn++) {
                    sum[m][nn] += a_reg[m] * Bs[k][tx * TN + nn];
                }
            }
        }

        __syncthreads();
    }

    // Write TM x TN results back to global memory.
    for (int m = 0; m < TM; m++) {
        for (int nn = 0; nn < TN; nn++) {
            C[(out_row + m) * n + out_col + nn] = sum[m][nn];
        }
    }
}

int main() {
    float *A, *B, *C;
    size_t bytes = N * N * sizeof(float);
    cudaMalloc(&A, bytes);
    cudaMalloc(&B, bytes);
    cudaMalloc(&C, bytes);

    dim3 block(BN / TN, BM / TM);  // 16 x 16 = 256 threads
    dim3 grid(N / BN, N / BM);     // 16 x 16 = 256 blocks

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    vectorized_matmul<<<grid, block>>>(A, B, C, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    printf("Time: %f ms\n", ms);

    double flops  = 2.0 * N * N * N;
    double tflops = (flops / (ms / 1000.0)) / 1e12;
    printf("TFLOP/s: %.3f\n", tflops);
    printf("A100 FP32 peak: 19.5 TFLOP/s\n");
    printf("Fraction of peak: %.1f%%\n", tflops / 19.5 * 100.0);

    cudaFree(A);
    cudaFree(B);
    cudaFree(C);

    return 0;
}
