#ifndef VECTOR_H
#define VECTOR_H



typedef struct vector vector;

struct vector
{
    /* member variables */
    int     dimension;
    double* data;
    int     ownData;

    /* copy constructor and destructor */
    void    (*copyVector)(vector*, vector*);
    vector* (*cloneVector)(vector*);
    void    (*destroyVector)(vector**);

    /* member functions */
    int  (*getdim)(vector*);
    int  (*readVectorFromFile)(vector*, const char*, int);
    void (*printVector)(vector*);
    int  (*printVector2File)(vector*, const char*);

};

/* constructors copy constructor and destructor*/
vector* vectorEmptyConstructor();
vector* vectorAllocConstructor(int length);
vector* vectorAssignConstructor(int length, double* arr);
void    copyVector(vector* v, vector* w);
vector* cloneVector(vector* w);
void    destroyVector(vector** v);

/* member functions */
int  getDim(vector* v);
int  dotProduct_serial(double* result, vector* x, vector* y);
int  dotProduct_parallel(double* result, vector* x, vector* y);
int  readVectorFromFile(vector* v, const char* filename, int N);
void printVector(vector* v);
int  printVector2File(vector* v, const char* filename);




typedef struct {
    int start;
    int end;
} IndexRange;

IndexRange calcIndex(int N, int thread_id, int num_threads);


#endif