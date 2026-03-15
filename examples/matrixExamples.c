#include <stdio.h>
#include <stdlib.h>
#include "matrix.h"
#include "definitions.h"


#define N 5

static double getRandomNumber(double min, double max);
static void   initRandomMatrix(matrix* m);


int main()
{
    srand(0);
    printf("=== Matrix Example ===\n\n");
    
    /* ------------------------------------------------------------
       1) Allocate and initialize matrix A
       ------------------------------------------------------------ */
    matrix* A = matrixAllocConstructor(ROW_MAJOR, N, N);
    initRandomMatrix(A);

    //print matrix
    printf("Matrix A:\n");
    A->printMatrix(A);
    printf("\n\n");
    
    /* ------------------------------------------------------------
       2) Construct matrix B from externally allocated data
       ------------------------------------------------------------ */
    int lda   = ((N + NUM_DOUBLES_PER_CACHE_LINE - 1 ) / NUM_DOUBLES_PER_CACHE_LINE) * NUM_DOUBLES_PER_CACHE_LINE;
    double* a = (double*)calloc(lda * N, sizeof(double));
    if(a == NULL) {
        printf("ERROR: malloc failed.\n");
        return 1;
    }

    for(int i = 0; i <  N; ++i) {
        for(int j = 0; j < N; ++j) {
            a[NUM_DOUBLES_PER_CACHE_LINE*i + j] = (double)(N*j + i);
        }
    }
    
    //input array needs to be padded
    matrix* B = matrixAssignConstructor(COLUMN_MAJOR, N, N, a, lda);


    //print matrix
    printf("Matrix B: \n");
    B->printMatrix(B);
    printf("\n\n");


    /* ------------------------------------------------------------
       3) Modify external array and show that B changes as well
       ------------------------------------------------------------ */
    a[0] = 42.0;
    printf("Matrix B modified: \n");
    B->printMatrix(B);
    printf("\n\n");



    /* ------------------------------------------------------------
       4) Matrix-vector product
       ------------------------------------------------------------ */
    vector* x = vectorAllocConstructor(N);
    vector* y = vectorAllocConstructor(N);
    for(int i = 0; i < N; ++i) { x->data[i] = 1.0; y->data[i] = 0.0; }

    multMatrixVector_parallel(B, x, y);

    //print result
    printf("y = B*x: \n");
    y->printVector(y);
    printf("\n\n");



    /* ------------------------------------------------------------
       5) Matrix-matrix product
       ------------------------------------------------------------ */
    matrix* C = matrixAllocConstructor(ROW_MAJOR, N, N);
    C->zeroMatrix(C);

    //matrix C needs to be zero matrix
    multMatrixMatrix_parallel(A, B, C);
   
    printf("\nMatrix C:\n");
    C->printMatrix(C);
    printf("\n\n");



    /* ------------------------------------------------------------
       6) Check Ownership
       ------------------------------------------------------------ */
    if(A->ownData)
        printf("Matrix A has own data allocated\n");

    if(B->ownData)
        printf("Matrix B has own data allocated\n");
    
    if(C->ownData)
        printf("Matrix C has own data allocated\n");

    
    /* ------------------------------------------------------------
       7) Cleanup
       ------------------------------------------------------------ */
    printf("\ndestroy matrices + vectors and free array\n");
    A->destroyMatrix(&A);
    B->destroyMatrix(&B);
    C->destroyMatrix(&C);

    x->destroyVector(&x);
    y->destroyVector(&y);
    
    free(a);//because B does not own it


    //check if freeing worked
    if(A == NULL)
        printf("Matrix A is now pointing to NULL!\n");

    if(B == NULL)
        printf("Matrix B is now pointing to NULL!\n");
    
    if(C == NULL)
        printf("Matrix C is now pointing to NULL!\n");
    
    if(x == NULL)
        printf("Vector x is now pointing to NULL!\n");
    
    if(y == NULL)
        printf("Vector y is now pointing to NULL!\n");
    

    return 0;    
}




static double getRandomNumber(double min, double max)
{
    //srand(time(NULL));
    double range = max - min;
    double unit = RAND_MAX/range;
    return min + (double)rand()/unit;
}


static void initRandomMatrix(matrix* A)
{
    int m = A->rows;
    int n = A->cols;
    int lda = A->leadDim;

    if (A->major_type == ROW_MAJOR) {
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                A->data[i*lda + j] = getRandomNumber(-1, 1);
            }
        }
    }
    else if (A->major_type == COLUMN_MAJOR) {
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < m; ++i) {
                A->data[i + lda*j] = getRandomNumber(-1, 1);
            }
        }
    }
}