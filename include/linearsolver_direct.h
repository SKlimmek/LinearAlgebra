#ifndef LINEARSOLVER_H
#define LINEARSOLVER_H

#include "matrix.h"
#include "vector.h"


typedef struct linearSolverDirect linearSolverDirect;

struct linearSolverDirect
{
    /* member variables */
    matrix* A;
    vector* b;
    vector* x;
    int*    p;         //pivot array
    int     setupGaussEliminationDone;
    int     setupLUDecompositionDone;
    int     LUDecompositionDone;
    int     setupLUSolveDone;

    /* member functions */
    int (*GaussElimination)(linearSolverDirect*);
    int (*LUDecomposition)(linearSolverDirect*);
    int (*LUSolve)(linearSolverDirect*);
};

/* constructor */
linearSolverDirect* linearSolverDirectEmptyConstructor();

int setupGaussElimination(linearSolverDirect* LS, matrix* A, vector* b, vector* x);
int setupLUDecomposition(linearSolverDirect* LS, matrix* A);
int setupLUSolve(linearSolverDirect* LS, vector* b, vector* x);

/* destructor */
void destroyLinearSolverDirect(linearSolverDirect** LS);

int GaussElimination(linearSolverDirect* LS); //Gauss elimination with partial pivoting
int LUDecomposition(linearSolverDirect* LS);  //LU decomposition with partial pivoting
int LUSolve(linearSolverDirect* LS);

#endif