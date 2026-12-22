// Minimal OpenMP STREAM-style triad benchmark: a[i] = b[i] + 3.0 * c[i].
// Reports best GB/s across 10 passes and self-checks the result.
//
// Build: gcc -O3 -fopenmp -o ram-stream ram-stream.c
// Usage: OMP_NUM_THREADS=6 ./ram-stream [array_mib=1024]
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char** argv) {
    long mib = 1024;
    if (argc > 1) {
        mib = strtol(argv[1], NULL, 10);
        if (mib <= 0) {
            fprintf(stderr, "error: array_mib must be positive\n");
            return 2;
        }
    }
    const long n = (mib * 1024L * 1024L) / (long) sizeof(double);
    double* a = malloc((size_t) n * sizeof(double));
    double* b = malloc((size_t) n * sizeof(double));
    double* c = malloc((size_t) n * sizeof(double));
    if (!a || !b || !c) {
        fprintf(stderr, "error: failed to allocate 3 x %ld MiB buffers\n", mib);
        free(a);
        free(b);
        free(c);
        return 1;
    }

    #pragma omp parallel for
    for (long i = 0; i < n; i++) {
        a[i] = 0.0;
        b[i] = 1.0;
        c[i] = 2.0;
    }

    double best = 0.0;
    for (int r = 0; r < 10; r++) {
        double t0 = omp_get_wtime();
        #pragma omp parallel for
        for (long i = 0; i < n; i++) {
            a[i] = b[i] + 3.0 * c[i];
        }
        double dt = omp_get_wtime() - t0;
        double gbs = dt > 0.0 ? (3.0 * (double) n * sizeof(double) / dt / 1e9) : 0.0;
        if (gbs > best) best = gbs;
    }

    const double check = a[n / 2];
    printf("threads=%d array_mib=%ld triad_best_GBps=%.1f check=%.1f\n",
           omp_get_max_threads(), mib, best, check);
    free(a);
    free(b);
    free(c);
    return check != 7.0 ? 1 : 0;
}
