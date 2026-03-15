#include <stdio.h>
#include <stdlib.h>

#include "vector.h"

#define N 10

static double getRandomNumber(double min, double max);
static void initRandomVector(vector* v);

int main()
{
    srand(0);
    printf("=== Vector Example ===\n\n");
    
    /* ------------------------------------------------------------
       1) Allocate and initialize vector v
       ------------------------------------------------------------ */
    vector* v = vectorAllocConstructor(N);
    initRandomVector(v);


    //print vector
    printf("Vector v:\n");
    v->printVector(v);
    printf("\n\n");


     /* ------------------------------------------------------------
       2) Construct vector w from externally allocated data
       ------------------------------------------------------------ */
    double* a = (double*)malloc(N*sizeof(double));
    if(a == NULL) {
        printf("ERROR: malloc failed.\n");
        return 1;
    }

    for(int i = 0; i < N; ++i) { a[i] = (double)i; }

    vector* w = vectorAssignConstructor(N, a);


    //print vector
    printf("Vector w: \n");
    w->printVector(w);
    printf("\n\n");


    /* ------------------------------------------------------------
       3) Modify external array and show that w changes as well
       ------------------------------------------------------------ */
    a[0] = 42.0;
    printf("Vector w modified: \n");
    w->printVector(w);
    printf("\n\n");


    /* ------------------------------------------------------------
       4) Dot product
       ------------------------------------------------------------ */
    double result;
    if(!dotProduct_parallel(&result, v, w)) { 
        printf("dot product between vector v and w: %f\n", result); 
    }


    /* ------------------------------------------------------------
       5) Clone vector w
       ------------------------------------------------------------ */
    vector* x = w->cloneVector(w);
    printf("Vector x: \n");
    x->printVector(x);
    printf("\n");


    /* ------------------------------------------------------------
       6) Modify w and show that x is unaffected
       ------------------------------------------------------------ */
    printf("w->data[1] = 3.14159\n");
    w->data[1] = 3.14159;

    printf("Vector x again (unaffected by changes in vector w): \n");
    x->printVector(x);
    printf("\n");


    /* ------------------------------------------------------------
       7) Check Ownership
       ------------------------------------------------------------ */
    if(v->ownData)
        printf("Vector v has own data allocated\n");

    if(w->ownData)
        printf("Vector w has own data allocated\n");
    
    if(x->ownData)
        printf("Vector x has own data allocated\n");

    
    /* ------------------------------------------------------------
       7) Cleanup
       ------------------------------------------------------------ */
    printf("\ndestroy vectors and free array\n");
    v->destroyVector(&v);
    w->destroyVector(&w);
    x->destroyVector(&x);
    free(a); //because w does not own it
    
    //check if freeing worked
    if(v == NULL)
        printf("Vector v is now pointing to NULL!\n");

    if(w == NULL)
        printf("Vector w is now pointing to NULL!\n");
    
    if(x == NULL)
        printf("Vector x is now pointing to NULL!\n");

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
    for(int i = 0; i < v->dimension; ++i)
    {
        v->data[i] = getRandomNumber(-1,1);
    }

}