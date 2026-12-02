#include <cuda_runtime.h>
#include <cstdio>

int main() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);

    if (err != cudaSuccess) {
        printf("cudaGetDeviceCount: %s\n", cudaGetErrorString(err));
        return 1;
    }

    printf("CUDA sees %d devices\n", count);

    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        char bus[32] = {};
        cudaGetDeviceProperties(&prop, i);
        cudaDeviceGetPCIBusId(bus, sizeof(bus), i);

        printf("GPU %d: %s, PCI %s\n", i, prop.name, bus);
    }

    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < count; ++j) {
            if (i == j) continue;

            int canAccess = -1;
            err = cudaDeviceCanAccessPeer(&canAccess, i, j);

            printf("GPU %d -> GPU %d: status=%s, canAccessPeer=%d\n",
                   i, j, cudaGetErrorString(err), canAccess);
        }
    }

    return 0;
}
