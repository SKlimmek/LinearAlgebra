#include <stdio.h>
#include <stdlib.h>
#include <unistd.h> // to change directoy to print to file
#include <malloc.h> // to allocate memory that is aligned with the cache line
#include <omp.h>
#include <immintrin.h>  // AVX + prefetch
#include <math.h>

#include "vector.h"
#include "definitions.h"


static inline double horizontal_sum_avx(__m256d v);

/* 
 * ---------------------------
 * constructors 
 * ---------------------------
 */

vector* vectorEmptyConstructor()
{
    vector* v;

    v = NULL;
    v = (vector*)malloc(sizeof(vector));
        
    if(v == NULL)
    {
        printf("ERROR in vectorEmptyConstructor(). Memory allocation failed\n");
        return NULL;;
    }

    /* initilaize member variables */
    v->dimension = 0;
    v->data      = NULL;
    v->ownData   = FALSE;

    /* attach member functions */
    v->copyVector         = NULL;
    v->cloneVector        = NULL;
    v->destroyVector      = NULL;
    v->getdim             = NULL;
    v->readVectorFromFile = NULL;
    v->printVector        = NULL;
    v->printVector2File   = NULL;

    return v;
}



vector* vectorAllocConstructor(int length)
{
    /* handle input */
    if(length <= 0)
    {
        printf("ERROR in vectorAllocConstructor(). Input <= 0\n");
        return NULL;
    }

    vector* v = vectorEmptyConstructor();
    if(v == NULL) { return NULL; }

    /* assign member variables */
    v->dimension = length;
    //v->data = (double*)malloc(length*sizeof(double));
    v->data = (double*)__mingw_aligned_malloc(length*sizeof(double), CACHE_LINE_SIZE);
    
    if(v->data == NULL){
        free(v);
        printf("ERROR in vectorAllocConstructor(). Memory allocation failed.\n");
        return NULL;
    }

    v->ownData = TRUE;

    /* attach member functions */
    v->copyVector         = copyVector;
    v->cloneVector        = cloneVector;
    v->destroyVector      = destroyVector;
    v->getdim             = getDim;
    v->readVectorFromFile = readVectorFromFile;
    v->printVector        = printVector;
    v->printVector2File   = printVector2File;

    return v;
}



vector* vectorAssignConstructor(int length, double *arr)
{
    /* handle input */
    if(length <= 0)
    {
        printf("ERROR in vectorAllocConstructor(). Input <= 0\n");
        return NULL;
    }

    if(arr == NULL) {
        printf("ERROR in vectorAssignConstructor(). NULL as input\n");
        return NULL;
    }

    vector* v = vectorEmptyConstructor();
    if(v == NULL) { return NULL; }
    
    /* assign member variables */
    v->dimension = length;
    v->data      = arr;
    v->ownData   = FALSE;

    /* attach member funcions */
    v->copyVector         = copyVector;
    v->cloneVector        = cloneVector;
    v->destroyVector      = destroyVector;
    v->getdim             = getDim;
    v->readVectorFromFile = readVectorFromFile;
    v->printVector        = printVector;
    v->printVector2File   = printVector2File;

    return v;
}






/* 
 * ---------------------------
 * deep copy constructor
 * copes w into v 
 * ---------------------------
 */

void copyVector(vector* v, vector* w)
{
    if(v->dimension != w->dimension)
    {
        printf("ERROR in copyVector(). Both vector dimensions do not align.\n");
        return;
    }

    int N = v->dimension;
    for(int i = 0; i < N; i++)
        v->data[i] = w->data[i];

}


vector* cloneVector(vector* w)
{
    int length = w->dimension;

    vector* v = vectorAllocConstructor(length);

    for(int i = 0; i < length; i++)
        v->data[i] = w->data[i];

    return v;
}




/* 
 * ---------------------------
 * destructor
 * ---------------------------
 */

void destroyVector(vector** v)
{
    if(*v == NULL){ return; }
    
    if((*v)->ownData && (*v)->data != NULL)
    {
        //free((*v)->data);
        __mingw_aligned_free((*v)->data);
        (*v)->data = NULL;
    }
    
    (*v)->ownData           = FALSE;
    (*v)->dimension         = 0;

    (*v)->copyVector         = NULL;
    (*v)->cloneVector        = NULL;
    (*v)->destroyVector      = NULL;
    (*v)->getdim             = NULL;
    (*v)->readVectorFromFile = NULL;
    (*v)->printVector        = NULL;
    (*v)->printVector2File   = NULL;

    free(*v);
    *v = NULL;
}







/* 
 * ---------------------------
 * vector operations
 * ---------------------------
 */

int getDim(vector* v)
{
    return v->dimension;
}




int dotProduct_serial(double* result, vector* x, vector* y)
{
    //handle inputs
    int n = x->getdim(x);
    int m = y->getdim(y);

    if(n != m){
        printf("ERROR in dotProduct_serial. Vector dimensions do not align\n");
        return (-1);
    }

    double* xd = x->data;
    double* yd = y->data;

    double sum = 0;
    for(int i = 0; i < n; i++)
        sum += xd[i]*yd[i];
    
    *result = sum;
    return 0;
}




int dotProduct_parallel(double* result, vector* x, vector* y)
{

    //handle inputs
    int N = x->getdim(x);
    int M = y->getdim(y);

    if(N != M){
        printf("ERROR in dotProduct_serial. Vector dimensions do not align\n");
        return (-1);
    }

    double* xd = x->data;
    double* yd = y->data;

    double thread_sum = 0.0;
    #pragma omp parallel reduction (+: thread_sum) shared(xd, yd)
    {
        int thread_id   = omp_get_thread_num();
        int num_threads = omp_get_num_threads();

        IndexRange index = calcIndex(N, thread_id, num_threads);

        int start_index = index.start;
        int end_index   = index.end;

        // starting the actual dot product
        __m256d sum = _mm256_setzero_pd();

        for(int i = start_index; i < end_index; i += NUM_DOUBLES_PER_CACHE_LINE)
        {
            //load first 4 doubles from x and y
            __m256d x_vec1 = _mm256_load_pd(xd + i); //_mm256_loadu_pd would be unaligned memory and therefore slower
            __m256d y_vec1 = _mm256_load_pd(yd + i);
            __m256d prod1  = _mm256_mul_pd(x_vec1, y_vec1);
            sum = _mm256_add_pd(sum, prod1);

            //load second 4 doubles from x and y
            __m256d x_vec2 = _mm256_load_pd(xd + i + 4); 
            __m256d y_vec2 = _mm256_load_pd(yd + i + 4);
            __m256d prod2  = _mm256_mul_pd(x_vec2, y_vec2);
            sum = _mm256_add_pd(sum, prod2);

            //pre-fetch the next array elements to avoid cache miss(es)
            __builtin_prefetch(xd + i + NUM_DOUBLES_PER_CACHE_LINE, 0, 1);
            __builtin_prefetch(yd + i + NUM_DOUBLES_PER_CACHE_LINE, 0, 1);
        }

        //horizontal sum of the 4 results in sum
        //double temp[4];
        //_mm256_storeu_pd(temp, sum); //temp is unaligned
        //thread_sum += temp[0] + temp[1] + temp[2] + temp[3];

        thread_sum = horizontal_sum_avx(sum);
    }

    *result = thread_sum;

    // handle remaining elements
    int remainder_start_inedx = N - N % NUM_DOUBLES_PER_CACHE_LINE;
    for (int i = remainder_start_inedx; i < N; ++i) {
        *result += xd[i] * yd[i];
    }
    
    return 0;
}









int readVectorFromFile(vector* v, const char* filename, int N)
{
    /* handle inputs */
    if(!(v->ownData))
    {
        printf("ERROR in readVectorFromFile(). Vector has no memory allocated (yet). It would overwrite other memory\n");
        return(-1);
    }

    if(v->dimension != N)
    {
        printf("ERROR in readVectorFromFile(). Dimesions of allocated Vector and Vector in file do not match.\n");
        return(-1);
    }

    FILE* file;
    file = fopen(filename, "r");
    if(file == NULL)
    {
        printf("ERROR in readVectorFromFile(). File could not be opened.\n");
        return(-1);
    }

    for(int i = 0; i < N; i++)
    {
        if(fscanf(file, "%lf", v->data+i) == EOF)
        {
            printf("ERROR in readVectorFromFile(). Reached EOF\n");
            return(-1);
        }
    }

    fclose(file);
    return 0;
}




void printVector(vector* v)
{
    /* handle inputs */
    if(v == NULL){
        printf("ERROR in printVector(). v == NULL\n");
        return;
    }

    int N = v->dimension;

    if(N <= 0)
    {
        printf("ERROR printVector(). length of vector <= 0\n");
        return;
    }

    for(int i = 0; i < N; i++)
        printf("%.15f\n", v->data[i]);
        
}



int  printVector2File(vector* v, const char* filename)
{
    if(v->data == NULL)
    {
        printf("ERROR in readVectorFromFile(). Data array points to NULL.\n");
        return(-1);
    }

    if(v->dimension < 1)
    {
        printf("ERROR in readVectorFromFile(). Vector dimension <= 0.\n");
        return(-1);
    }

    chdir("assets"); 

    FILE* file;
    file = fopen(filename, "w");
    if(file == NULL)
    {
        printf("ERROR in readVectorFromFile(). File could not be opened.\n");
        return(-1);
    }

    int N = v->dimension;

    for(int i = 0; i < N; i++)
    {
        if(fprintf(file, "%.15f\n", v->data[i]) == EOF)
        {
            printf("ERROR in readVectorFromFile(). Reached EOF\n");
            return(-1);
        }
    }

    fclose(file);
    chdir("..");

    return 0;
}
















IndexRange calcIndex(int N, int thread_id, int num_threads)
{
    IndexRange index;

    //calculate index ranges for each thread that align with cache lines
    int num_total_cache_lines  = N / NUM_DOUBLES_PER_CACHE_LINE;
    float num_cache_lines_per_thread = (float)num_total_cache_lines / num_threads;

    int min_num_cache_lines_per_thread = floor(num_cache_lines_per_thread);
    int max_num_cache_lines_per_thread = ceil(num_cache_lines_per_thread);

 
    //amount of threads that take max_num_cache_lines_per_thread
    int num_threads_with_max_cache_lines = num_total_cache_lines - min_num_cache_lines_per_thread*num_threads;

    //set start and end indices for each thread
    int start_cache_line = 0, end_cache_line = 0;
    if(thread_id < num_threads_with_max_cache_lines)  {
        start_cache_line = thread_id * max_num_cache_lines_per_thread;
        end_cache_line   = start_cache_line + max_num_cache_lines_per_thread;
    }
    else {
        start_cache_line = thread_id * min_num_cache_lines_per_thread + num_threads_with_max_cache_lines;
        end_cache_line   = start_cache_line + min_num_cache_lines_per_thread;
    }

    index.start = start_cache_line * NUM_DOUBLES_PER_CACHE_LINE;
    index.end   = end_cache_line * NUM_DOUBLES_PER_CACHE_LINE;

    return index;
}


static inline double horizontal_sum_avx(__m256d v) {
    __m128d low = _mm256_castpd256_pd128(v);
    __m128d high = _mm256_extractf128_pd(v, 1);
    __m128d sum1 = _mm_add_pd(low, high);
    __m128d shuffled = _mm_shuffle_pd(sum1, sum1, 0x1);
    __m128d sum2 = _mm_add_sd(sum1, shuffled);
    return _mm_cvtsd_f64(sum2);
}