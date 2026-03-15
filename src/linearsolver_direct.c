#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <assert.h>

#include "matrix.h"
#include "vector.h"
#include "linearsolver_direct.h"
#include "definitions.h"

/*
* ------------------------------
* Constructor
* ------------------------------
*/
linearSolverDirect* linearSolverDirectEmptyConstructor()
{
    linearSolverDirect* LS;

    LS = NULL;
    LS = (linearSolverDirect*)malloc(sizeof(linearSolverDirect));

    if(LS == NULL)
    {
        printf("ERROR in linearSolverDirectEmptyConstructor(). Memory allocation failed\n");
        assert(LS != NULL);
    }


    /* initialize member variables */
    LS->A                         = NULL;
    LS->b                         = NULL;
    LS->x                         = NULL;
    LS->p                         = NULL;
    LS->setupGaussEliminationDone = FALSE;
    LS->setupLUDecompositionDone  = FALSE;
    LS->LUDecompositionDone       = FALSE;
    LS->setupLUSolveDone          = FALSE;

    /* attach member function */
    LS->GaussElimination = NULL;
    LS->LUDecomposition  = NULL;
    LS->LUSolve          = NULL;
}


/* 
 * ---------------------------
 * destructor
 * ---------------------------
 */

void destroyLinearSolverDirect(linearSolverDirect** LS)
{
    if(*LS == NULL){ return; }
    
    /* set member variables NULL */
    (*LS)->A                         = NULL;
    (*LS)->b                         = NULL;
    (*LS)->x                         = NULL;
    (*LS)->setupGaussEliminationDone = FALSE;
    (*LS)->setupLUDecompositionDone  = FALSE;
    (*LS)->LUDecompositionDone       = FALSE;
    (*LS)->setupLUSolveDone          = FALSE;

    if((*LS)->p != NULL)
    {
        free((*LS)->p);
        (*LS)->p = NULL;
    }   

    /* set member functions NULL */
    (*LS)->GaussElimination = NULL;
    (*LS)->LUDecomposition  = NULL;
    (*LS)->LUSolve          = NULL;


    free(*LS);
    *LS = NULL;
}










int setupGaussElimination(linearSolverDirect* LS, matrix* A, vector* b, vector* x)
{
    /* handle input */
    if(A == NULL)
    {
        printf("ERROR in setupGaussElimination(). Matrix A of linear solver is NULL.\n");
        return(-1);
    }

    if(b == NULL)
    {
        printf("ERROR in setupGaussElimination(). Vector b of linear solver is NULL.\n");
        return(-1);
    }

    if(x == NULL)
    {
        printf("ERROR in setupGaussElimination(). Vector x of linear solver is NULL.\n");
        return(-1);
    }

    if(A->cols != b->dimension)
    {
        printf("ERROR in setupGaussElimination(). Vector b dimension does not match matrix A dimension.\n");
        return(-1);
    }

    if(b->dimension != x->dimension)
    {
        printf("ERROR in setupGaussElimination(). Vector b dimension does not match vector x dimension.\n");
        return(-1);
    }

    /* attach matrix and vectors to linear solver */
    LS->A                         = A;
    LS->b                         = b;
    LS->x                         = x;
    LS->GaussElimination          = GaussElimination;
    LS->setupGaussEliminationDone = TRUE;

    return 0;
}












int setupLUDecomposition(linearSolverDirect* LS, matrix* A)
{
    /* handle input */
    if(A == NULL)
    {
        printf("ERROR in setupLUDecomposition(). Matrix A of linear solver is NULL.\n");
        return(-1);
    }

    

    if(A->cols != A->rows)
    {
        printf("ERROR in setupLUDecomposition(). Matrix is non-square matrix.\n");
        return(-1);
    }

    /* attach matrix and vectors to linear solver */
    LS->A                = A;
    LS->LUDecomposition  = LUDecomposition;
    LS->LUSolve          = LUSolve;

    int dim = A->rows;
    LS->p = (int*)malloc(sizeof(int)*dim);
    if(LS->p == NULL)
    {
        printf("ERROR in setupLUDecomposition(). Memory alloccation failed.\n");
        return(-1);
    }

    LS->setupLUDecompositionDone = TRUE;
    

    return 0;
}











int setupLUSolve(linearSolverDirect* LS, vector* b, vector* x)
{
    // handle inputs
    if(!(LS->LUDecompositionDone))
    {
        printf("ERROR in setupLUSove(). LU decomposition is not done yet.\n");
        return(-1);
    }

    if(b == NULL)
    {
        printf("ERROR in setupLUSolve(). Vector b of linear solver is NULL.\n");
        return(-1);
    }

    if(x == NULL)
    {
        printf("ERROR in setupLUSolve(). Vector x of linear solver is NULL.\n");
        return(-1);
    }

    if(LS->A->cols != b->dimension)
    {
        printf("ERROR in setupLUSolve(). Vector b dimension does not match matrix A dimension.\n");
        return(-1);
    }

    if(b->dimension != x->dimension)
    {
        printf("ERROR in setupLUSolve(). Vector b dimension does not match vector x dimension.\n");
        return(-1);
    }

    /* attach vectors to linear solver */
    LS->b  = b;
    LS->x  = x;

    LS->setupLUSolveDone = TRUE;

    return 0;
}

















/*
* ------------------------------
* Gauss Elimination
* ------------------------------
*/

int GaussElimination(linearSolverDirect* LS)
{
    if(!(LS->setupGaussEliminationDone))
    {
        printf("ERROR in GaussElimination(). Setup is not done.\n");
        return(-1);
    }
    
    int l;
    double temp;
    matrix* M = LS->A;
    vector* v = LS->b;
    vector* x = LS->x;

    for(int k = 0; k < M->rows; k++)
    {
        /* find pivot row */
        l = k;
        for(int i = k+1; i < M->rows; i++)
        {
            if( fabs(M->data2D[i][k]) > fabs(M->data2D[l][k]) )
                l = i;
        }


        /* check if pivot element is zero */
        if(M->data2D[l][k] == 0)
        {
            printf("Matrix not invertible\n");
            return(-1);
        }
        
                
        /* swap rows if necessary */
        if(l != k)
        {
            /* matrix A */
            for(int i = 0; i < M->cols; i++)
            {
                temp            = M->data2D[k][i];
                M->data2D[k][i] = M->data2D[l][i];
                M->data2D[l][i] = temp;
            }

            /* vector b */
            temp       = v->data[k]; 
            v->data[k] = v->data[l];
            v->data[l] = temp;        
        }
        
        

        /* subtract rows to get zero column underneath kth diagonal element */
        for(int i = k+1; i < M->rows; i++)
        {
            double factor = M->data2D[i][k]/M->data2D[k][k];

            for(int j = 0; j < M->cols; j++)
            {
                M->data2D[i][j] -= factor * M->data2D[k][j]; 
            }

            v->data[i] -= factor * v->data[k];
        }

    }
    



    /*
    * ------------------------------
    * back substitution
    * ------------------------------
    */

   

    double sum = 0;
    for(int i = M->rows-1; i >= 0; i--)
    {
        sum = 0;
        for(int j = i+1; j < M->rows; j++)
            sum += M->data2D[i][j] * x->data[j];

        x->data[i] = (v->data[i] - sum)/M->data2D[i][i];
    }   

    
    return 0;
}













/*
 * ------------------------------
 * lu decomposition
 * ------------------------------
 */




int LUDecomposition(linearSolverDirect* LS)
{
    if(!(LS->setupLUDecompositionDone))
    {
        printf("ERROR in LUDecomposition(). Setup is not done.\n");
        return(-1);
    }
    
    int l;
    double temp;
    matrix* M = LS->A;
    int*    p = LS->p;

    for(int k = 0; k < M->rows; k++)
    {
       
        
        /* find pivot row */
        l = k;
        for(int i = k+1; i < M->rows; i++)
        {
            if( fabs(M->data2D[i][k]) > fabs(M->data2D[l][k]) )
                l = i;
        }
         p[k] = l;

       /* check if pivot element is zero */
        if(M->data2D[l][k] == 0)
        {
            printf("Matrix not invertible\n");
            return(-1);
        }
        
                
        /* swap rows if necessary */
        if(l != k)
        {
            /* matrix A */
            for(int i = 0; i < M->cols; i++)
            {
                temp            = M->data2D[k][i];
                M->data2D[k][i] = M->data2D[l][i];
                M->data2D[l][i] = temp;
            }       
        }
        
        
        double factor;
        
        for(int i = k+1; i < M->rows; i++)
        {
            factor = -M->data2D[i][k]/M->data2D[k][k];
            M->data2D[i][k] = -factor;                         //entry L-matrix

            for(int j = k+1; j < M->cols; j++)
            {
                M->data2D[i][j] += factor * M->data2D[k][j];   //entry U-matrix
            }

        }

    }
    

    LS->LUDecompositionDone = TRUE;
   
    return 0;
}
















/*
 * ------------------------------
 * solve LU*x = P*b
 * ------------------------------
 */




int LUSolve(linearSolverDirect* LS)
{
    if(!(LS->setupLUSolveDone))
    {
        printf("ERROR in LUSolve(). setup for LU decomposition is not done.\n");
        return(-1);
    }

    /*
    * ------------------------------
    * apply pivotin to b vector
    * ------------------------------
    */
    vector* b = LS->b;
    vector* x = LS->x;
    matrix* M = LS->A;
    int*    p = LS->p;
    double temp;
    int N = LS->A->rows;

    for(int i = 0; i < N; i++)
    {
        temp          = b->data[p[i]];
        b->data[p[i]] = b->data[i];
        b->data[i]    = temp;
    }


    /*
    * ------------------------------
    * forward substitution 
    * ------------------------------
    */

    double sum = 0;
    for(int i = 0; i < M->rows; i++)
    {
        sum = 0;
        for(int j = 0; j < i; j++)
            sum += M->data2D[i][j] * x->data[j];

        x->data[i] = (b->data[i] - sum);
    }   
    
    


    /*
    * ------------------------------
    * backward substitution 
    * ------------------------------
    */

    for(int i = M->rows-1; i >= 0; i--)
    {
        sum = 0;
        for(int j = i+1; j < M->rows; j++)
            sum += M->data2D[i][j] * x->data[j];

        x->data[i] = (x->data[i] - sum)/M->data2D[i][i];
    }   

    return 0;
}

