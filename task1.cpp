#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>

#define N_BYTES 64

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int dims[2] = {5, 5};
    int periods[2] = {0, 0};
    MPI_Comm cart_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &cart_comm);

    int my_rank_cart;
    MPI_Comm_rank(cart_comm, &my_rank_cart);
    
    int coords[2];
    MPI_Cart_coords(cart_comm, my_rank_cart, 2, coords);
    int current_row = coords[0], current_col = coords[1];

    int blen = N_BYTES + MPI_BSEND_OVERHEAD;
    void *bs_buf = malloc(blen);
    MPI_Buffer_attach(bs_buf, blen);

    unsigned char *msg = (unsigned char*)malloc(N_BYTES);
    for (int i = 0; i < N_BYTES; ++i) msg[i] = i;

    double start = MPI_Wtime();

    if (current_row == 0 && current_col == 0) {
        printf("---Процесс (0,0): начал рассылку сообщения---\n");
    }

    MPI_Status status;
    int src_rank, dst_rank;

    if (current_row == 0) {
        if (current_col == 0) {
            if (current_col + 1 < 5) {
                int dest_coords[2] = {0, current_col + 1};
                MPI_Cart_rank(cart_comm, dest_coords, &dst_rank);

                printf("Процесс (%d,%d) отправляет в (%d,%d)\n", current_row, current_col, 0, current_col+1);

                MPI_Bsend(msg, N_BYTES, MPI_BYTE, dst_rank, 100, cart_comm);
            }
        } else {
            int src_coords[2] = {0, current_col - 1};
            MPI_Cart_rank(cart_comm, src_coords, &src_rank);

            MPI_Recv(msg, N_BYTES, MPI_BYTE, src_rank, 100, cart_comm, &status);

            // printf("Процесс (%d,%d) получил от (%d,%d)\n", current_row, current_col, 0, current_col-1);

            if (current_col + 1 < 5) {
                int dest_coords[2] = {0, current_col + 1};
                MPI_Cart_rank(cart_comm, dest_coords, &dst_rank);

                printf("Процесс (%d,%d) отправляет в (%d,%d)\n", current_row, current_col, 0, current_col+1);

                MPI_Bsend(msg, N_BYTES, MPI_BYTE, dst_rank, 100, cart_comm);
            }
        }
    }

    MPI_Barrier(cart_comm);

    if (current_row == 0) {
        if (current_row + 1 < 5) {
            int dest_coords[2] = {current_row + 1, current_col};
            MPI_Cart_rank(cart_comm, dest_coords, &dst_rank);

            printf("Процесс (%d,%d) отправляет вниз в (%d,%d)\n", current_row, current_col, current_row+1, current_col);

            MPI_Bsend(msg, N_BYTES, MPI_BYTE, dst_rank, 200, cart_comm);
        }
    } else {
        int src_coords[2] = {current_row - 1, current_col};
        MPI_Cart_rank(cart_comm, src_coords, &src_rank);

        MPI_Recv(msg, N_BYTES, MPI_BYTE, src_rank, 200, cart_comm, &status);

        // printf("Процесс (%d,%d) получил от (%d,%d)\n", current_row, current_col, current_row-1, current_col);

        if (current_row + 1 < 5) {
            int dest_coords[2] = {current_row + 1, current_col};
            MPI_Cart_rank(cart_comm, dest_coords, &dst_rank);

            printf("Процесс (%d,%d) отправляет вниз в (%d,%d)\n", current_row, current_col, current_row+1, current_col);

            MPI_Bsend(msg, N_BYTES, MPI_BYTE, dst_rank, 200, cart_comm);
        }
    }

    MPI_Barrier(cart_comm);

    double end = MPI_Wtime();
    double local_time = end - start;
    double max_time;
    MPI_Reduce(&local_time, &max_time, 1, MPI_DOUBLE, MPI_MAX, 0, cart_comm);

    if (my_rank_cart == 0) {
        printf("Время полной рассылки сообщения %lf\n", max_time);
    }

    int detached_size;
    void *det_addr;
    MPI_Buffer_detach(&det_addr, &detached_size);

    free(bs_buf);
    free(msg);

    MPI_Comm_free(&cart_comm);
    MPI_Finalize();
    return 0;
}

