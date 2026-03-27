#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <mpi.h>

#include <mpi-ext.h>
#include <signal.h>
#include <string.h> 

#define  Max(a,b) ((a)>(b)?(a):(b))
#define  N 160

#define SPARES 1   //РЕЗЕРВНЫЕ ПРОЦЕССЫ

double   maxeps = 0.1e-7;
int itmax = 10;

int i, j;
double eps;

double (*A)[N];
double (*B)[N];

int myrank, ranksize;
int startrow, lastrow, nrow;

MPI_Comm main_comm;
MPI_Errhandler errh;

int has_died = 0;
int it_global = 0;

int workers;
int is_worker;

void relax();
void resid();
void init();
void verify();
void checkpoint_write(int it);
int  checkpoint_read(int *it);
void error_handler(MPI_Comm *, int *, ...);

MPI_Request req[4];
MPI_Status status[4];

int main (int argc, char **argv) {

	MPI_Init (&argc, &argv);
	
    main_comm = MPI_COMM_WORLD;
	MPI_Comm_rank(main_comm, &myrank);
	MPI_Comm_size (main_comm, &ranksize);
	
	// Создаём обработчик ошибок
	MPI_Comm_create_errhandler(error_handler, &errh);
    // Привязываем обработчик к главному коммуникатору
    MPI_Comm_set_errhandler(main_comm, errh);

    workers = ranksize - SPARES;
    is_worker = (myrank < workers);

    if (is_worker) {
    
        startrow = (myrank * N) / workers;
        lastrow = ((myrank + 1) * N) / workers - 1;
        nrow = lastrow - startrow + 1;

        A = malloc((nrow + 2) * N * sizeof(double));
        B = malloc(nrow * N * sizeof(double));

        if (!checkpoint_read(&it_global)) {
            init();
            it_global = 0;
        }
    }

    MPI_Barrier(main_comm);
	
	for (; it_global <= itmax; it_global++) {

        eps = 0.0;

        //==========ЭМУЛЯЦИЯ РЕАЛЬНОГО СБОЯ==========
        if (myrank == 1 && it_global == 3 && !has_died) {
            printf("ПРОЦЕСС %d СДОХ\n", myrank);
            fflush(stdout);
            raise(SIGKILL);
        }

        relax();
        resid();

        double global_eps;
        MPI_Allreduce(&eps, &global_eps, 1, MPI_DOUBLE,
                      MPI_MAX, main_comm);

        if (myrank == 0) {
            printf("it=%3d eps=%e\n", it_global, global_eps);
        }

        checkpoint_write(it_global);

        if (global_eps < maxeps) break;

        MPI_Barrier(main_comm);
    }
	
	if (is_worker)
		verify();
	
	MPI_Finalize ();
	
	return 0;
}


//==========ЗАПИСЬ ЧЕКПОИНТА В ФАЙЛ==========
void checkpoint_write (int it) {
    MPI_File fh;
    char fname[64];
    sprintf (fname, "chk_rank_%d.dat", myrank);

    MPI_File_open (MPI_COMM_SELF, fname,
                  MPI_MODE_CREATE | MPI_MODE_WRONLY,
                  MPI_INFO_NULL, &fh);

    MPI_File_write (fh, &it, 1, MPI_INT, MPI_STATUS_IGNORE);
    MPI_File_write (fh, &eps, 1, MPI_DOUBLE, MPI_STATUS_IGNORE);
    MPI_File_write (fh, A, (nrow + 2) * N, MPI_DOUBLE, MPI_STATUS_IGNORE);

    MPI_File_close (&fh);
}


//==========ЧТЕНИЕ ЧЕКПОИНТА ИЗ ФАЙЛА==========
int checkpoint_read (int *it) {
    MPI_File fh;
    char fname[64];
    sprintf (fname, "chk_rank_%d.dat", myrank);

    if (MPI_File_open (MPI_COMM_SELF, fname,
                      MPI_MODE_RDONLY,
                      MPI_INFO_NULL, &fh) != MPI_SUCCESS)
        return 0;

    MPI_File_read (fh, it, 1, MPI_INT, MPI_STATUS_IGNORE);
    MPI_File_read (fh, &eps, 1, MPI_DOUBLE, MPI_STATUS_IGNORE);
    MPI_File_read (fh, A, (nrow + 2) * N, MPI_DOUBLE, MPI_STATUS_IGNORE);

    MPI_File_close (&fh);
    return 1;
}


//==========ОБРАБОТЧИК==========
void error_handler(MPI_Comm *comm, int *err, ...)
{
    if (has_died) return;
    has_died = 1;

    fprintf(stderr, "ВОССТАНОВЛЕНИЕ\n");

    MPIX_Comm_revoke(*comm);
    MPIX_Comm_shrink(*comm, &main_comm);

    MPI_Comm_set_errhandler(main_comm, errh);
    MPI_Comm_rank(main_comm, &myrank);
    MPI_Comm_size(main_comm, &ranksize);

    workers   = ranksize - SPARES;
    is_worker = (myrank < workers);

    if (is_worker) {
    
    	if (A) free(A);
    	if (B) free(B);
    	
        startrow = (myrank * N) / workers;
        lastrow = ((myrank + 1) * N) / workers - 1;
        nrow = lastrow - startrow + 1;

        A = malloc((nrow + 2) * N * sizeof(double));
        B = malloc(nrow * N * sizeof(double));

        int it_load;
        if (checkpoint_read(&it_load))
            it_global = it_load + 1;
        else {
            init();
            it_global = 0;
        }

        fprintf(stderr, "ВОССТАНОВЛЕН ПРОЦЕСС С rank=%d, ПРОДОЛЖИМ С ИТЕРАЦИИ %d\n", myrank, it_global);
    }
}


void init()
{ 
	for(i=0; i<=nrow; i++)
	for(j=0; j<=N-1; j++)
	{
		if(i==0 || i==N-1 || j==0 || j==N-1) A[i][j]= 0.;
		else A[i-1][j]= ( 1. + startrow + i - 1 + j ) ;
	}
} 


void relax()
{
	for(i=1; i<=nrow; i++){
		if (((i==1)&&(myrank==0))||((i==nrow)&&(myrank==workers-1))) 
			continue;
		for(j=1; j<=N-2; j++)
			B[i-1][j] = (A[i-1][j]+A[i+1][j]+A[i][j-1]+A[i][j+1])/4.;
	}
	
	if (myrank!=0)
		MPI_Recv(&A[0][0],N,MPI_DOUBLE, myrank-1, 1215, main_comm, &status[0]);
		
	if (myrank != workers-1)
		MPI_Send(&A[nrow][0],N,MPI_DOUBLE, myrank+1, 1215, main_comm);
	
	if (myrank != workers-1)
		MPI_Recv(&A[nrow+1][0],N,MPI_DOUBLE, myrank+1, 1216, main_comm, &status[0]);
	
	if (myrank != 0)
		MPI_Send(&A[1][0],N,MPI_DOUBLE, myrank-1, 1216, main_comm);
}


void resid()
{
	for(i=1; i<=nrow; i++){
		if (((i==1)&&(myrank==0))||((i==nrow)&&(myrank==ranksize-1))) 
			continue;
		for(j=1; j<=N-2; j++){
			double e;
			e = fabs(A[i][j] - B[i-1][j]);         
			A[i][j] = B[i-1][j]; 
			eps = Max(eps,e);
		}
	}
}


void verify()
{
	double s;
	s=0.;
	for(i=0; i<=nrow+1; i++)
	for(j=0; j<=N-1; j++)
	{
		s=s+A[i][j]*(i+1)*(j+1)/(N*N);
	}
	
	double global_s = 0.0;
    MPI_Reduce(&s, &global_s, 1, MPI_DOUBLE,
               MPI_SUM, 0, main_comm);

    if (myrank == 0)
        printf("S = %f\n", global_s);
}
