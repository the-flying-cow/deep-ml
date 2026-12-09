#include <cuda_runtime.h>
#include <vector>

__global__ void index_kernel(int* out, int n) {
    // Compute this thread's global index and, if it is < n, write it to out.
    int i= blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n){
        out[i]= i;
    }
}

std::vector<int> global_thread_indices(int n) {
    // 1. allocate device memory for n ints
    // 2. launch the kernel with enough threads to cover n
    // 3. copy the result back to the host and return it
    if (n <= 0) {
        return {};
    }


    const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(int);

    int* d_out= nullptr;
    if (cudaMalloc(&d_out, bytes) != cudaSuccess){
        return {};
    }

    constexpr int threads= 256;
    const int blocks= (n + threads - 1)/threads;

    index_kernel<<<blocks, threads>>>(d_out, n);

    if (cudaGetLastError() != cudaSuccess){
        cudaFree(d_out);
        return {};
    }

    std::vector<int> out(static_cast<std::size_t>(n));
    if (cudaMemcpy(out.data(), d_out, bytes, cudaMemcpyDeviceToHost) != cudaSuccess){
        cudaFree(d_out);
        return {};
    }

    cudaFree(d_out);
    return out;
}   
