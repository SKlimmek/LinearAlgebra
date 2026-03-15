#ifndef MATRIX_H
#define MATRIX_H

#include "vector.h"

typedef struct matrix matrix;

struct matrix
{
    /* member variables */
    int      rows;       // number of rows
    int      cols;       // number of cols
    double*  data;       // array with data
    int      ownData;    // does matrix have ownership of data (and hence must free it)?
    int      major_type; // 1 row-mjor, 2 column-major
    int      leadDim;    // leading dimension (for padding) >= rows (or cols)

    /* destructor */
    void (*destroyMatrix)(matrix**);

    /* member functions */
    int  (*multMatVec)(matrix*, vector*, vector*);
    int  (*multMatMat)(matrix*, matrix*, matrix*);
    void (*setMajorType)(matrix*, int);
    void (*zeroMatrix)(matrix*);
    int  (*readMatrixFromFile)(matrix*, const char*, int, int);
    void (*printMatrix)(matrix*);
    int  (*printMatrix2File)(matrix*, const char*);
    

};


/* constructors and destructor*/
matrix* matrixEmptyConstructor();
matrix* matrixAllocConstructor(int major_type, int rows, int cols);
matrix* matrixAssignConstructor(int major_type, int rows, int cols, double* arr, int lda);
void    destroyMatrix(matrix** M);

/* member functions */
int  multMatrixVector_serial(matrix* M, vector* x, vector* y);
int  multMatrixVector_parallel(matrix* M, vector* x, vector* y);
int  multMatrixMatrix_parallel(matrix* A, matrix* B, matrix* C);
void zeroMatrix(matrix* M);
int  readMatrixFromFile(matrix* M, const char* filename, int rows, int cols);
void printMatrix(matrix* M);
int  printMatrix2File(matrix* M, const char* filename);




#endif