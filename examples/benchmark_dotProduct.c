#include "vector.h"

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

#define N 20 * 1000 * 1000
#define reps 30


static double getRandomNumber(double min, double max);
static void initRandomVector(vector* v);

int main()
{
    //create vectors
    vector* v = vectorAllocConstructor(N);
    vector* w = vectorAllocConstructor(N);

    //initialize values
    initRandomVector(v);
    initRandomVector(w);


    int procs = omp_get_num_procs();       // how many logical CPUs are vacant
    int max_default = omp_get_max_threads(); // OpenMP default 

    printf("num procs = %d\nomp default max threads = %d\n", procs, max_default);



    double result_serial   = 0.0;
    double result_parallel = 0.0;

    //warm-up  to avoid "first run" bias
    dotProduct_serial(&result_serial, v, w);
    dotProduct_parallel(&result_parallel, v, w);


    

    //serial timing  (force 1 thread)
    omp_set_num_threads(1);
    double t0 = omp_get_wtime();
    for(int i = 0; i < reps; ++i) {
        dotProduct_serial(&result_serial, v, w);
    }
    double t1 = omp_get_wtime();
    double t_serial = (t1 - t0) / reps;




    //parallel timing
    omp_set_num_threads(max_default);
    t0 = omp_get_wtime();
    for(int i = 0; i < reps; ++i) {
        dotProduct_parallel(&result_parallel, v, w);
    }
    t1 = omp_get_wtime();
    double t_parallel = (t1 - t0) / reps;


    //print stats
    printf("Dot product benchmark (N=%d, reps=%d, max threads=%d):\n", N, reps, omp_get_max_threads());
    printf("Serial:   %f seconds\n", t_serial);
    printf("Parallel: %f seconds\n", t_parallel);
    if(t_parallel > 0.0) {
        printf("speed-up factor: %f\n", t_serial/t_parallel);
    }
    printf("Result difference fabs(serial - parallel): %f", fabs(result_serial - result_parallel));



    //free memory
    v->destroyVector(&v);
    w->destroyVector(&w);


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
