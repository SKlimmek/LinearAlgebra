#include "vector.h"
#include "matrix.h"
#include "definitions.h"

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

#define N 2048
#define reps 10


static double getRandomNumber(double min, double max);
static void   initRandomVector(vector* v);
static void   initRandomMatrix(matrix* m);
static double max_abs_diff(vector* v, vector* w);



int main()
{
    //create vector and Matrix
    vector* x          = vectorAllocConstructor(N);
    matrix* A          = matrixAllocConstructor(COLUMN_MAJOR, N, N);
    vector* y_serial   = vectorAllocConstructor(N);
    vector* y_parallel = vectorAllocConstructor(N);

    //initialize values
    initRandomVector(x);
    initRandomMatrix(A);


    int procs = omp_get_num_procs();       // how many logical CPUs are vacant
    int max_default = omp_get_max_threads(); // OpenMP default 

    printf("num procs = %d\nomp default max threads = %d\n", procs, max_default);




    //warm-up  to avoid "first run" bias
    multMatrixVector_serial(A, x, y_serial);
    multMatrixVector_parallel(A, x, y_parallel);


    

    //serial timing  (force 1 thread)
    omp_set_num_threads(1);
    double t0 = omp_get_wtime();
    for(int i = 0; i < reps; ++i) {
        multMatrixVector_serial(A, x, y_serial);
    }
    double t1 = omp_get_wtime();
    double t_serial = (t1 - t0) / reps;




    //parallel timing
    omp_set_num_threads(max_default);
    t0 = omp_get_wtime();
    for(int i = 0; i < reps; ++i) {
        multMatrixVector_parallel(A, x, y_parallel);
    }
    t1 = omp_get_wtime();
    double t_parallel = (t1 - t0) / reps;


    //print stats
    printf("MatVec benchmark (N=%d, reps=%d, max threads=%d):\n", N, reps, omp_get_max_threads());
    printf("Serial:   %f seconds\n", t_serial);
    printf("Parallel: %f seconds\n", t_parallel);
    if(t_parallel > 0.0) {
        printf("speed-up factor: %f\n", t_serial/t_parallel);
    }
    printf("Result difference max(fabs(y_serial - y_parallel)): %f", max_abs_diff(y_serial, y_parallel));

    printf("\n\nA: %d x %d, lda=%d, x=%d, y=%d\n",
       A->rows, A->cols, A->leadDim, x->dimension, y_serial->dimension);

    #pragma omp parallel
    {
    #pragma omp single
    printf("threads in parallel region: %d\n", omp_get_num_threads());
    }

    double flops = 2.0 * (double)N * (double)N; // per matvec
    printf("Serial:   %.6f s (%.2f GFLOP/s)\n", t_serial, (flops / t_serial) / 1e9);
    printf("Parallel: %.6f s (%.2f GFLOP/s)\n", t_parallel, (flops / t_parallel) / 1e9);

    //free memory
    A->destroyMatrix(&A);
    x->destroyVector(&x);
    y_serial->destroyVector(&y_serial);
    y_parallel->destroyVector(&y_parallel);


    return 0;
}





static double getRandomNumber(double min, double max)
{
    //srand(time(NULL));
    double range = max - min;
    double unit = RAND_MAX/range;
    return min + (double)rand()/unit;
}

static void initRandomVector(vector* v)
{
    for(int i = 0; i < N; ++i)
    {
        v->data[i] = getRandomNumber(-1,1);
    }

}

static void initRandomMatrix(matrix* A)
{
    int m = A->rows;
    int n = A->cols;
    int lda = A->leadDim;

    for(int j = 0; j < n; ++j) {
        for(int i = 0; i < m; ++i) {
            A->data[i + lda*j] = getRandomNumber(-1,1);
        }
    }
}

static double max_abs_diff(vector* v, vector* w)
{
    double max_diff = 0.0;
    for(int i = 0; i < N; ++i) {
        double fab_diff = fabs(v->data[i] - w->data[i]);
        if(fab_diff > max_diff) { max_diff = fab_diff; }
    }
    return max_diff;
}
