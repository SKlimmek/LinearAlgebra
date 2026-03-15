CC      = gcc
SRCDIR  = src/
INCDIR  = -Iinclude
OBJDIR  = obj/
BINDIR  = bin/
OPT     = -O3
CFLAGS  = -Wall -Wextra -mavx -mfma -fopenmp

OBJ = $(OBJDIR)vector.o $(OBJDIR)matrix.o $(OBJDIR)linearsolver_direct.o

all: $(BINDIR)main.exe
	./$(BINDIR)main.exe

$(BINDIR)main.exe: $(SRCDIR)main.c $(OBJ)
	$(CC) $(CFLAGS) $(SRCDIR)main.c $(OBJ) $(INCDIR)  -o $(BINDIR)main.exe

$(OBJDIR)vector.o: $(SRCDIR)vector.c include/vector.h
	$(CC) -c  $(CFLAGS) $(SRCDIR)vector.c $(INCDIR) -o $(OBJDIR)vector.o

$(OBJDIR)matrix.o: $(SRCDIR)matrix.c include/matrix.h
	$(CC) -c $(CFLAGS) $(SRCDIR)matrix.c $(INCDIR) -o $(OBJDIR)matrix.o

$(OBJDIR)linearsolver_direct.o: $(SRCDIR)linearsolver_direct.c include/linearsolver_direct.h
	$(CC) -c $(CFLAGS) $(SRCDIR)linearsolver_direct.c $(INCDIR) -o $(OBJDIR)linearsolver_direct.o

benchmark_dotProduct:	$(BINDIR)benchmark_dotProduct.exe
	./$(BINDIR)benchmark_dotProduct.exe

$(BINDIR)benchmark_dotProduct.exe: examples/benchmark_dotProduct.c $(SRCDIR)vector.c
	$(CC) $(CFLAGS) examples/benchmark_dotProduct.c $(OBJ) $(INCDIR)  -o $(BINDIR)benchmark_dotProduct.exe

benchmark_MatVec:	$(BINDIR)benchmark_MatVec.exe 
	./$(BINDIR)benchmark_MatVec.exe

$(BINDIR)benchmark_MatVec.exe: examples/benchmark_MatVec.c $(SRCDIR)matrix.c $(SRCDIR)vector.c
	$(CC) $(CFLAGS) examples/benchmark_MatVec.c $(OBJ) $(INCDIR)  -o $(BINDIR)benchmark_MatVec.exe

vectorExamples:	$(BINDIR)vectorExamples.exe examples/vectorExamples.c $(OBJ)
	./$(BINDIR)vectorExamples.exe

$(BINDIR)vectorExamples.exe: examples/vectorExamples.c $(SRCDIR)vector.c
	$(CC) $(CFLAGS) examples/vectorExamples.c $(OBJ) $(INCDIR)  -o $(BINDIR)vectorExamples.exe

matrixExamples:	$(BINDIR)matrixExamples.exe 
	./$(BINDIR)matrixExamples.exe

$(BINDIR)matrixExamples.exe: examples/matrixExamples.c $(OBJ)
	$(CC) $(CFLAGS) examples/matrixExamples.c $(OBJ) $(INCDIR) -o $(BINDIR)matrixExamples.exe




