#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define N 64

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    int dims[2] = {5, 5};
    int periods[2] = {0, 0};
    MPI_Comm cart_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &cart_comm);

    double start = MPI_Wtime();

    int coords[2];
    MPI_Cart_coords(cart_comm, rank, 2, coords);

    char buffer[N];
    for (int i = 0; i < N; i++) buffer[i] = i;

    if (coords[0] == 0 && coords[1] == 0) {
        printf("---Процесс (0,0) начал передачу сообщения---\n");
    }

    MPI_Bcast(buffer, N, MPI_BYTE, 0, cart_comm);

    printf("Процесс %d получил сообщение!\n", rank);

    MPI_Barrier(cart_comm);

    double end = MPI_Wtime();
    double local_time = end - start;

    double max_time;
    MPI_Reduce(&local_time, &max_time, 1, MPI_DOUBLE, MPI_MAX, 0, cart_comm);

    if (rank == 0) {
        printf("Время доставки сообщения: %lf\n", max_time);
    }

    MPI_Finalize();
    return 0;
}


