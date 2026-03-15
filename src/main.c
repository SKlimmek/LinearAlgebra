#include <stdio.h>
#include "vector.h"
#include "matrix.h"
#include "definitions.h"
#include <omp.h>

#define N 20
#define LDA 24

int main()
{
    printf("Start programme:\n\n");
    vector* v       = vectorAllocConstructor(N);
    vector* w       = vectorAllocConstructor(N);
    vector* matdata = vectorAllocConstructor(LDA*LDA);
    

    for(int i = 0; i < N; i++)
    {
        v->data[i] = 1.0f;
        w->data[i] = 0.0f;
    }

    w->printVector(w);
    printf("\n\n");

    int idx  = 1.0f;
    for(int i = 0; i < LDA*LDA; i++) {matdata->data[i] = 0.0f;}

    for(int i = 0; i < N; i++) {
        for(int j = 0; j < N; j++){
            matdata->data[j*LDA + i] = idx;
            idx++;
        }
    }
    
    matrix* a  =  matrixAssignConstructor(COLUMN_MAJOR, 20, 20, matdata->data, LDA);

    matdata->printVector(matdata);
    
    a->printMatrix(a);

    omp_set_num_threads(2);

        
    multMatrixVector_parallel(a, v, w);        


    //printf("result is: %d\n", result);
    //v->printVector(v);
    printf("\n\nMatrix-Vector product in column-major is:\n");
    w->printVector(w);

    printf("\n\nreturn 0\n");
    return 0;
}