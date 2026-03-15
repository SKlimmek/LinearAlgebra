#include <stdio.h>
#include <stdlib.h>
#include <malloc.h> // to allocate memory that is aligned with the cache line
#include <omp.h>
#include <immintrin.h>  // AVX + prefetch

#include "matrix.h"
#include "vector.h"
#include "definitions.h"


static void blockMultMatrixMatrix(matrix* A, matrix* B, matrix* C);
static inline double horizontal_sum_avx(__m256d v);


/* 
 * ---------------------------
 * constructors 
 * ---------------------------
 */

matrix* matrixEmptyConstructor()
{
    matrix* M;

    M = NULL;
    M = (matrix*)malloc(sizeof(matrix));

    if(M == NULL)
    {
        printf("ERROR in matrixEmptyConstructor(). Memory allocation failed\n");
        return NULL;
    }

    /* initialize member variables */
    M->rows       = 0;
    M->cols       = 0;
    M->data       = NULL;
    M->ownData    = FALSE;
    M->major_type = 0;

    /* attach member functions */
    M->destroyMatrix       = NULL;

    M->multMatVec          = NULL;
    M->multMatMat          = NULL;
    M->zeroMatrix          = NULL;
    M->readMatrixFromFile  = NULL;
    M->printMatrix         = NULL;
    M->printMatrix2File    = NULL;

    return M;
}


matrix* matrixAllocConstructor(int major_type, int m, int n)
{
    /* handle inputs */
    if(m <= 0 || n <= 0)
    {
        printf("ERROR in matrixAllocConstructor(). Input parameters not valid.\n");
        return NULL;
    }

    matrix* M = matrixEmptyConstructor();

    /* assign member variables */
    M->rows       = m;
    M->cols       = n;
    M->major_type = major_type;

    int padded_array_length;

    /* allocate memory according to major type */
    if(major_type == ROW_MAJOR)
    {
        int lda                 = ((n+NUM_DOUBLES_PER_CACHE_LINE-1)/NUM_DOUBLES_PER_CACHE_LINE)*NUM_DOUBLES_PER_CACHE_LINE;
        M->leadDim              = lda;
        padded_array_length     = m * lda;
    }

    if(major_type == COLUMN_MAJOR)
    {
        int lda                 = ((m+NUM_DOUBLES_PER_CACHE_LINE-1)/NUM_DOUBLES_PER_CACHE_LINE)*NUM_DOUBLES_PER_CACHE_LINE;
        M->leadDim              = lda;
        padded_array_length     = lda * n;
        
    }

    if((major_type != ROW_MAJOR) && (major_type != COLUMN_MAJOR))
    {
        printf("ERROR in matrixAllocConstructor(). Wrong major type passed.\n");
        return NULL;
    }
    
    //M->data = (double*)malloc(sizeof(double)*n*m);
    M->data = __mingw_aligned_malloc(padded_array_length*sizeof(double), CACHE_LINE_SIZE);
    if(M->data == NULL)
    {
        free(M);
        printf("ERROR in matrixAllocConstructor(). Memory allocation for data failed.\n");
        return NULL;
    }
    
    M->ownData = TRUE;

    
    /* attach member functions */
    M->destroyMatrix       = destroyMatrix;

    M->multMatVec          = multMatrixVector_serial;
    M->multMatMat          = multMatrixMatrix_parallel;
    M->zeroMatrix          = zeroMatrix;
    M->readMatrixFromFile  = readMatrixFromFile;
    M->printMatrix         = printMatrix;
    M->printMatrix2File    = printMatrix2File;

    return M;
}


matrix* matrixAssignConstructor(int major_type, int m, int n, double* arr, int lda)
{

    /*
     * --------------------------------------
     * passed array MUST already be padded! 
     *--------------------------------------- 
    */

    /* handle inputs */
    if(m <= 0 || n <= 0)
    {
        printf("ERROR in matrixAssignConstructor(). Input parameters not valid.\n");
        return NULL;
    }

    if(arr == NULL)
    {
        printf("WARNING in matrixAssignConstructor(). Input array is NULL.\n");
        return NULL;
    }

    if(lda%NUM_DOUBLES_PER_CACHE_LINE)
    {
        printf("WARNING in matrixAssignConstructor(). Leading dimension of matrix is not a multiple of the cache line size.\n");
        return NULL;
    }

    if(major_type == ROW_MAJOR)
    {
        if(lda < 1 || lda < n)
        {
            printf("WARNING in matrixAssignConstructor(). Leading dimension of matrix must be greater than max(1, nCols).\n");
            return NULL;
        }
    }

    if(major_type == COLUMN_MAJOR)
    {
        if(lda < 1 || lda < m)
        {
            printf("WARNING in matrixAssignConstructor(). Leading dimension of matrix must be greater than max(1, nRows).\n");
            return NULL;
        }
    }



    matrix* M = matrixEmptyConstructor();

    /* assign member variables */
    M->rows       = m;
    M->cols       = n;
    M->data       = arr;
    M->major_type = major_type;
    M->leadDim    = lda;
    M->ownData    = FALSE;

    
    /* attach member functions */
    M->destroyMatrix       = destroyMatrix;

    M->multMatVec          = multMatrixVector_serial;
    M->multMatMat          = multMatrixMatrix_parallel;
    M->zeroMatrix          = zeroMatrix;
    M->readMatrixFromFile  = readMatrixFromFile;
    M->printMatrix         = printMatrix;
    M->printMatrix2File    = printMatrix2File;

    return M;
}






/* 
 * ---------------------------
 * destructor
 * ---------------------------
 */

void destroyMatrix(matrix** M)
{
    if(*M == NULL){ return; }
    
    if((*M)->ownData && (*M)->data != NULL)
    {
        //free((*M)->data);
        __mingw_aligned_free((*M)->data);
        (*M)->data = NULL;
    }
        
        

    (*M)->ownData             = FALSE;
    (*M)->rows                = 0;
    (*M)->cols                = 0;
    (*M)->leadDim             = 0;
    (*M)->major_type          = 0;

    (*M)->destroyMatrix       = NULL;
    (*M)->multMatVec          = NULL;
    (*M)->multMatMat          = NULL;
    (*M)->setMajorType        = NULL;
    (*M)->zeroMatrix          = NULL;
    (*M)->readMatrixFromFile  = NULL;
    (*M)->printMatrix         = NULL;
    (*M)->printMatrix2File    = NULL;


    free(*M);
    *M = NULL;
}






/* 
 * ---------------------------
 * matrix operations
 * ---------------------------
 */


int multMatrixVector_serial(matrix* M, vector* x, vector* y)
{
    int m      = M->rows;
    int n      = M->cols;

    // handle inputs
    if(n != x->dimension)
    {
        printf("ERROR in multMatrixVector(). Dimensions of matrix M and vector x mismatch\n");
        return(-1);
    }

    if(m != y->dimension)
    {
        printf("ERROR in multMatrixVector(). Dimensions of matrix M and vector y mismatch\n");
        return(-1);
    }

    double sum = 0;
    double* xd = x->data;
    double* yd = y->data;
    double* md = M->data;
    int lda    = M->leadDim;

    if(M->major_type == ROW_MAJOR)
    {
        for(int i = 0; i < m; i++)
        {
            sum = 0;
            for(int j = 0; j < n; j++)
            {
                sum += md[i*lda + j] * xd[j];
            }
            yd[i] = sum;
        }
    }
    else if(M->major_type == COLUMN_MAJOR)
    {
        // y = 0
        for (int i = 0; i < m; ++i) {
            yd[i] = 0.0;
        }

        // y += A(:,j) * x[j]
        for (int j = 0; j < n; ++j) {
            double xj = xd[j];
            for (int i = 0; i < m; ++i) {
                yd[i] += md[i + lda*j] * xj;
            }
        }
    }
    else
    {
        printf("ERROR in multMatrixVector(). unknown Matrix major type.\n");
        return (-1);
    }
    

    return 0;
}


int multMatrixVector_parallel(matrix* M, vector* x, vector* y)
{
    int m = M->rows;
    int n = M->cols;

    // handle inputs
    if(n != x->dimension)
    {
        printf("ERROR in multMatrixVector(). Dimensions of matrix and vector mismatch\n");
        return(-1);
    }

    if(m != y->dimension)
    {
        printf("ERROR in multMatrixVector(). Dimensions of vectors mismatch\n");
        return(-1);
    }

    double* xd         = x->data;
    double* yd         = y->data;  
    double* md         = M->data;
    int lda            = M->leadDim;
    int remaining_rows_start_index = m - (m % 8);


    #pragma omp parallel for
    for (int i = 0; i < m; ++i) {
        yd[i] = 0.0;
    }


    /* 
    * ---------------------------
    * Case: row major type 
    * ---------------------------
    */

    if(M->major_type == ROW_MAJOR)
    {
        #pragma omp parallel 
        {
            int thread_id   = omp_get_thread_num();
            int num_threads = omp_get_num_threads();

            IndexRange index = calcIndex(m, thread_id, num_threads);

            for(int j = 0; j < n; j += NUM_DOUBLES_PER_CACHE_LINE) {

                //load registers for vector x
                __m256d x_register1 = _mm256_load_pd(xd + j);
                __m256d x_register2 = _mm256_load_pd(xd + j + 4);

                __builtin_prefetch(yd, 0, 1);
                __builtin_prefetch(md + (index.start+0)*lda + j, 0, 1);
                __builtin_prefetch(md + (index.start+1)*lda + j, 0, 1);
                __builtin_prefetch(md + (index.start+2)*lda + j, 0, 1);
                __builtin_prefetch(md + (index.start+3)*lda + j, 0, 1);
                __builtin_prefetch(md + (index.start+4)*lda + j, 0, 1);
                __builtin_prefetch(md + (index.start+5)*lda + j, 0, 1);
                __builtin_prefetch(md + (index.start+6)*lda + j, 0, 1);
                __builtin_prefetch(md + (index.start+7)*lda + j, 0, 1);

                for(int i = index.start; i < index.end; i++) {

                    __m256d sum = _mm256_setzero_pd();
                    
                    //load first 4 doubles from M[i] into registers
                    __m256d mi_register   = _mm256_load_pd(md + i*lda + j);
                    __m256d prod_register = _mm256_mul_pd(mi_register, x_register1);
                    sum = _mm256_add_pd(sum, prod_register);
                    //sum = _mm256_fmadd_pd(mi_register, x_register1, sum);

                    //load second 4 doubles from M[i] into registers
                    mi_register   = _mm256_load_pd(md + i*lda + j + 4);
                    prod_register = _mm256_mul_pd(mi_register, x_register2);
                    sum = _mm256_add_pd(sum, prod_register);
                    //sum = _mm256_fmadd_pd(mi_register, x_register2, sum);

                    //horizontal sum of registers
                    *(yd + i) += horizontal_sum_avx(sum);   
                }
            }
        }




        //handle remaining rows
        for(int j = 0; j < n; j += NUM_DOUBLES_PER_CACHE_LINE){

            //load registers for vector x
            __m256d x_register1 = _mm256_load_pd(xd + j);
            __m256d x_register2 = _mm256_load_pd(xd + j + 4);

            for(int i = remaining_rows_start_index; i < m; i++) {

                __m256d sum = _mm256_setzero_pd();
                    
                //load first 4 doubles from M[i] into registers
                __m256d mi_register   = _mm256_load_pd(md + i*lda + j);
                __m256d prod_register = _mm256_mul_pd(mi_register, x_register1);
                sum = _mm256_add_pd(sum, prod_register);
                //sum = _mm256_fmadd_pd(mi_register, x_register1, sum);

                //load second 4 doubles from M[i] into registers
                mi_register   = _mm256_load_pd(md + i*lda + j + 4);
                prod_register = _mm256_mul_pd(mi_register, x_register2);
                sum = _mm256_add_pd(sum, prod_register);
                //sum = _mm256_fmadd_pd(mi_register, x_register2, sum);

                //horizontal sum of registers
                *(yd + i) += horizontal_sum_avx(sum);   
            }
        }


    }






    /* 
    * ---------------------------
    * Case: column major type 
    * ---------------------------
    */


    if(M->major_type == COLUMN_MAJOR)
    {
        #pragma omp parallel
        {
            int thread_id   = omp_get_thread_num();
            int num_threads = omp_get_num_threads();

            IndexRange index = calcIndex(m, thread_id, num_threads);

            for (int j = 0; j < n; ++j) {
                __m256d xj = _mm256_set1_pd(xd[j]);

                for (int i = index.start; i < index.end; i += NUM_DOUBLES_PER_CACHE_LINE) {
                    __m256d y0 = _mm256_load_pd(yd + i + 0);
                    __m256d y1 = _mm256_load_pd(yd + i + 4);

                    __m256d a0 = _mm256_load_pd(md + i + lda * j + 0);
                    __m256d a1 = _mm256_load_pd(md + i + lda * j + 4);

                    y0 = _mm256_fmadd_pd(a0, xj, y0);
                    y1 = _mm256_fmadd_pd(a1, xj, y1);

                    _mm256_store_pd(yd + i + 0, y0);
                    _mm256_store_pd(yd + i + 4, y1);
                }
            }
        }

        //handle remaining rows
        for (int j = 0; j < n; ++j) {
                __m256d xj = _mm256_set1_pd(xd[j]);

                int i = remaining_rows_start_index;  // Start from where the full blocks ended

                if (m%8 >= 4) {
                    __m256d y0 = _mm256_loadu_pd(yd + i);
                    __m256d a0 = _mm256_loadu_pd(md + i + lda * j);
                    y0 = _mm256_fmadd_pd(a0, xj, y0);
                    _mm256_storeu_pd(yd + i, y0);
                    i += 4;
                }

                // Handle 1–3 remaining scalar rows (if any)
                for (; i < m; ++i) {
                    yd[i] += md[i + lda * j] * xd[j];
                }
            }
    }

    return 0;
}





int  multMatrixMatrix_parallel(matrix* A, matrix* B, matrix* C)
{
    int c_rows    = C->rows;
    int c_cols    = C->cols;
    
    //handle inputs
    if(A->rows != c_rows || B->cols != c_cols)
    {
        printf("ERROR in multMatrixMatrix(). Dimensions mismatch with C matrix\n");
        return(-1);
    }

    if(A->cols !=  B->rows)
    {
        printf("ERROR in multMatrixMatrix(). Dimensions of A and B mismatch\n");
        return(-1);
    }

    if(A->data == NULL || B->data == NULL || C->data == NULL)
    {
        printf("ERROR in multMatrixMatrix(). Data of Matrix A or B is NULL\n");
        return(-1);
    }

    //matrix multiplication
    
    
    
    if(A->major_type == ROW_MAJOR && B->major_type == COLUMN_MAJOR)
    {
        /*
         ***********************
         * row_major * column_major
         ***********************
         */

         //assumes that C matrix is zero matrix
         
        
        blockMultMatrixMatrix(A, B, C);
    }
    else
    {
        /*
        ***********************
        * row_major * row_major
        ***********************
        */

        printf("ERROR in multMatrixMatrix(): Both matrices are in row major form. Bad performance\n");       
    
    }


    return 0;
}




void setMajorType(matrix* M, int MajorType)
{
    if(M == NULL)
    {
        printf("ERROR in setMajorType. Wrong parameter passed to function. No new major type is set!\n");
    }
    
    if(MajorType == ROW_MAJOR || MajorType == COLUMN_MAJOR)
    {
         M->major_type = MajorType;
    }
    else
    {
        printf("ERROR in setMajorType. Wrong parameter passed to function. No new major type is set!\n");
    }
   
}


void zeroMatrix(matrix* M)
{
    double* md = M->data;
    int lda    = M->leadDim;

    if(M->major_type == ROW_MAJOR)
    {
        for(int i = 0; i < M->rows; i++){
            for(int j = 0; j < M->cols; j++){
                md[i * lda + j] = 0.0f;
            }
    }
    }
    else if(M->major_type == COLUMN_MAJOR)
    {
        for(int i = 0; i < M->rows; i++){
            for(int j = 0; j < M->cols; j++){
                md[i  + lda * j] = 0.0f;
            }
    }
    }
    else
    {
        printf("ERROR in zeroMatrix(). Unknown Matrix major type.\n");
        return;
    }
    
}



int readMatrixFromFile(matrix* M, const char* filename, int rows, int cols)
{
    /* handle inputs */
    if(!(M->ownData))
    {
        printf("ERROR in readMatrixFromFile(). Matrix has no memory allocated yet.\n");
        return(-1);
    }

    if(M->rows != rows || M->cols != cols)
    {
        printf("ERROR in readMatrixFromFile(). Dimesions of allocated Matrix and Matzrix in file do not match.\n");
        return(-1);
    }



    FILE* file;
    file = fopen(filename, "r");
    if(file == NULL)
    {
        printf("ERROR in readMatrixFromFile(). File could not be opened.\n");
        return(-1);
    }

    double* md = M->data;
    int lda    = M->leadDim;

    if(M->major_type == COLUMN_MAJOR)
    {
        for(int i = 0; i < rows; i++)
        {
            for(int j = 0; j < cols; j++)
            {
                if(fscanf(file, "%lf", &(md[i * lda + j])) == EOF)
                {
                    printf("ERROR in readMatrixFromFile(). Reached EOF\n");
                    return(-1);
                }
            }
        }
    }
    else
    {
        for(int i = 0; i < rows; i++)
        {
            for(int j = 0; j < cols; j++)
            {
                if(fscanf(file, "%lf", &(md[i + lda * j])) == EOF)
                {
                    printf("ERROR in readMatrixFromFile(). Reached EOF\n");
                    return(-1);
                }
            }
        }
    }
    
    
    fclose(file);
    return 0;
}







void printMatrix(matrix* M)
{
    if(M == NULL){
        printf("ERROR in printMatrix(). m == NULL\n");
        return;
    }
    
    int n = M->rows;
    int m = M->cols;

    if(n <= 0 || m <= 0){
        printf("ERROR in printMatrix(). Dimensions worng\n");
        return;
    }

    double* md = M->data;
    int lda    = M->leadDim;

    if(M->major_type == ROW_MAJOR)
    {
        for(int i = 0; i < n; i++){
            for(int j = 0; j < m; j++){
                printf("%.15f\t", md[i*lda + j]);
            }
            printf("\n");
        }
    }
    else if(M->major_type == COLUMN_MAJOR)
    {
        for(int i = 0; i < n; i++){
            for(int j = 0; j < m; j++){
                printf("%.15f\t", md[i + lda*j]);
            }
            printf("\n");
        }
    }

}






int printMatrix2File(matrix* M, const char* filename)
{
    //needs to yet to be defined
    matrix* A = M; 
    A->cols = 42;
    printf(filename);
    return 0;
}














static void blockMultMatrixMatrix(matrix* A, matrix* B, matrix* C)
{
    const int m = A->rows;
    const int n = A->cols;
    const int k = B->cols;

    const int lda = A->leadDim;
    const int ldb = B->leadDim;
    const int ldc = C->leadDim;

    const double* ad = A->data;
    const double* bd = B->data;
    double* cd       = C->data;

    const int remaining_rows_start = m - (m % NUM_DOUBLES_PER_CACHE_LINE);

    #pragma omp parallel
    {
        int thread_id   = omp_get_thread_num();
        int num_threads = omp_get_num_threads();

        IndexRange index = calcIndex(m, thread_id, num_threads);

        for (int ii = index.start; ii < index.end; ii += BLOCK_SIZE) {
            const int i_max = (ii + BLOCK_SIZE < index.end) ? (ii + BLOCK_SIZE) : index.end;

            for (int jj = 0; jj < k; jj += BLOCK_SIZE) {
                const int j_max = (jj + BLOCK_SIZE < k) ? (jj + BLOCK_SIZE) : k;

                for (int kk = 0; kk < n; kk += BLOCK_SIZE) {
                    const int k_max = (kk + BLOCK_SIZE < n) ? (kk + BLOCK_SIZE) : n;

                    for (int i = ii; i < i_max; ++i) {
                        for (int j = jj; j < j_max; ++j) {
                            __m256d vsum = _mm256_setzero_pd();
                            int p = kk;

                            for (; p + 3 < k_max; p += 4) {
                                __m256d va = _mm256_loadu_pd(ad + i * lda + p);
                                __m256d vb = _mm256_loadu_pd(bd + p + j * ldb);
                                vsum = _mm256_fmadd_pd(va, vb, vsum);
                            }

                            double sum = horizontal_sum_avx(vsum);

                            for (; p < k_max; ++p) {
                                sum += ad[i * lda + p] * bd[p + j * ldb];
                            }

                            cd[i * ldc + j] += sum;
                        }
                    }
                }
            }
        }
    }

    // Restzeilen nur EINMAL bearbeiten
    for (int ii = remaining_rows_start; ii < m; ii += BLOCK_SIZE) {
        const int i_max = (ii + BLOCK_SIZE < m) ? (ii + BLOCK_SIZE) : m;

        for (int jj = 0; jj < k; jj += BLOCK_SIZE) {
            const int j_max = (jj + BLOCK_SIZE < k) ? (jj + BLOCK_SIZE) : k;

            for (int kk = 0; kk < n; kk += BLOCK_SIZE) {
                const int k_max = (kk + BLOCK_SIZE < n) ? (kk + BLOCK_SIZE) : n;

                for (int i = ii; i < i_max; ++i) {
                    for (int j = jj; j < j_max; ++j) {
                        __m256d vsum = _mm256_setzero_pd();
                        int p = kk;

                        for (; p + 3 < k_max; p += 4) {
                            __m256d va = _mm256_loadu_pd(ad + i * lda + p);
                            __m256d vb = _mm256_loadu_pd(bd + p + j * ldb);
                            vsum = _mm256_fmadd_pd(va, vb, vsum);
                        }

                        double sum = horizontal_sum_avx(vsum);

                        for (; p < k_max; ++p) {
                            sum += ad[i * lda + p] * bd[p + j * ldb];
                        }

                        cd[i * ldc + j] += sum;
                    }
                }
            }
        }
    }
}






static inline double horizontal_sum_avx(__m256d v) {
    __m128d low = _mm256_castpd256_pd128(v);
    __m128d high = _mm256_extractf128_pd(v, 1);
    __m128d sum1 = _mm_add_pd(low, high);
    __m128d shuffled = _mm_shuffle_pd(sum1, sum1, 0x1);
    __m128d sum2 = _mm_add_sd(sum1, shuffled);
    return _mm_cvtsd_f64(sum2);
}