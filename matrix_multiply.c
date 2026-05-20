#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include <math.h>
#include <string.h>

extern void blacs_get_(int *icontxt, int *what, int *val);
extern void blacs_gridinit_(int *icontxt, char *order, int *nprow, int *npcol, int order_len);
extern void blacs_gridinfo_(int *icontxt, int *nprow, int *npcol, int *myrow, int *mycol);
extern void descinit_(int *desc, int *m, int *n, int *mb, int *nb,
                      int *irsrc, int *icsrc, int *ictxt, int *lld, int *info);
extern int numroc_(int *n, int *nb, int *iproc, int *isrcproc, int *nprocs);
extern void pdgemm_(char *transa, char *transb, int *m, int *n, int *k,
                    double *alpha, double *A, int *ia, int *ja, int *desca,
                    double *B, int *ib, int *jb, int *descb,
                    double *beta, double *C, int *ic, int *jc, int *descc,
                    int transa_len, int transb_len);

void print_matrix_simple(const char* name, double *mat, int rows, int cols, int max_print) {
    printf("Матрица %s (%d x %d, показан фрагмент):\n", name, rows, cols);
    int r = (rows < max_print) ? rows : max_print;
    int c = (cols < max_print) ? cols : max_print;

    for (int i = 0; i < r; i++) {
        for (int j = 0; j < c; j++) {
            printf("%8.2f ", mat[i + j * rows]);
        }
        printf("\n");
    }
    printf("\n");
}

void print_distribution_map(const char* name, int rows, int cols, int nb, int nprow, int npcol) {
    int blocks_r = (rows + nb - 1) / nb;
    int blocks_c = (cols + nb - 1) / nb;

    printf("=== Карта распределения блоков %s (ID процессов) ===\n", name);
    for (int i = 0; i < blocks_r; i++) {
        for (int j = 0; j < blocks_c; j++) {
            int p_row = i % nprow;
            int p_col = j % npcol;
            int rank = p_row * npcol + p_col;
            printf("%3d ", rank);
        }
        printf("\n");
    }
    printf("\n");
}

int local_to_global(int local_idx, int nb, int proc_coord, int nprocs) {
    int block_idx = local_idx / nb; 
    int offset = local_idx % nb;
    int global_block_idx = block_idx * nprocs + proc_coord;
    return global_block_idx * nb + offset;
}

double* gather_matrix(double *local_mat, int gl_rows, int gl_cols, int loc_rows, int loc_cols, 
                      int nb, int nprow, int npcol, int myrow, int mycol) {
    int my_rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    double *full_mat = NULL;
    if (my_rank == 0) full_mat = (double*)calloc(gl_rows * gl_cols, sizeof(double));

    double *recv_buf = NULL;
    if (my_rank == 0) recv_buf = (double*)malloc(gl_rows * gl_cols * sizeof(double));

    for (int p = 0; p < nprocs; p++) {
        int p_row = p / npcol; 
        int p_col = p % npcol;

        int p_loc_r, p_loc_c;
        if (my_rank == p) {
            p_loc_r = loc_rows;
            p_loc_c = loc_cols;
            if (my_rank != 0) {
                MPI_Send(&loc_rows, 1, MPI_INT, 0, 0, MPI_COMM_WORLD);
                MPI_Send(&loc_cols, 1, MPI_INT, 0, 1, MPI_COMM_WORLD);
                MPI_Send(local_mat, loc_rows * loc_cols, MPI_DOUBLE, 0, 2, MPI_COMM_WORLD);
            }
        } else if (my_rank == 0) {
            MPI_Recv(&p_loc_r, 1, MPI_INT, p, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Recv(&p_loc_c, 1, MPI_INT, p, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Recv(recv_buf, p_loc_r * p_loc_c, MPI_DOUBLE, p, 2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }

        if (my_rank == 0) {
            double *src = (p == 0) ? local_mat : recv_buf;
            for (int j = 0; j < p_loc_c; j++) {
                int global_col = local_to_global(j, nb, p_col, npcol);
                if (global_col >= gl_cols) continue;
                for (int i = 0; i < p_loc_r; i++) {
                    int global_row = local_to_global(i, nb, p_row, nprow);
                    if (global_row >= gl_rows) continue;
                    full_mat[global_row + global_col * gl_rows] = src[i + j * p_loc_r];
                }
            }
        }
        MPI_Barrier(MPI_COMM_WORLD);
    }
    if (my_rank == 0) free(recv_buf);
    return full_mat;
}

void serial_dgemm(int m, int n, int k, double *A, double *B, double *C) {
    for (int j = 0; j < n; j++) {
        for (int l = 0; l < k; l++) {
            double temp = B[l + j * k];
            for (int i = 0; i < m; i++) {
                C[i + j * m] += A[i + l * m] * temp;
            }
        }
    }
}

void auto_grid(int total_procs, int *nprow, int *npcol) {
    int sq = (int)sqrt(total_procs);
    while (sq > 0) {
        if (total_procs % sq == 0) {
            *nprow = sq;
            *npcol = total_procs / sq;
            break;
        }
        sq--;
    }
}

void random_matrix(double *mat, int rows, int cols) {
    for (int j = 0; j < cols; j++)
        for (int i = 0; i < rows; i++)
            mat[i + j * rows] = (double)(rand() % 10);
}

int main(int argc, char **argv) {
    int my_id, numprocs;
    int context, myrow, mycol, nprow, npcol;
    int m, n, k, nb;
    int descA[9], descB[9], descC[9];
    double *A = NULL, *B = NULL, *C = NULL;
    int info;
    double start_time, end_time;
    int locrA = 0, loccA = 0, locrB = 0, loccB = 0, locrC = 0, loccC = 0;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_id);
    MPI_Comm_size(MPI_COMM_WORLD, &numprocs);

    if (my_id == 0) {
        m = 8; k = 8; n = 8; nb = 2;

        if (argc > 1) m = atoi(argv[1]);
        if (argc > 2) k = atoi(argv[2]);
        if (argc > 3) n = atoi(argv[3]);
        if (argc > 4) nb = atoi(argv[4]);

        auto_grid(numprocs, &nprow, &npcol);

        printf("Настройки:\n");
        printf("  A: %d x %d\n  B: %d x %d\n  C: %d x %d\n", m, k, k, n, m, n);
        printf("  Сетка процессов: %d x %d (Всего %d)\n", nprow, npcol, numprocs);
        printf("  Размер блока: %d\n", nb);
        
        print_distribution_map("A", m, k, nb, nprow, npcol);
        print_distribution_map("B", k, n, nb, nprow, npcol);
        print_distribution_map("C", m, n, nb, nprow, npcol);
    }

    MPI_Bcast(&m, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&k, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&nprow, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&npcol, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&nb, 1, MPI_INT, 0, MPI_COMM_WORLD);

    int zero = 0;
    blacs_get_(&zero, &zero, &context);
    blacs_gridinit_(&context, "Row", &nprow, &npcol, 3);
    blacs_gridinfo_(&context, &nprow, &npcol, &myrow, &mycol);

    if (myrow < nprow && mycol < npcol) {
        locrA = numroc_(&m, &nb, &myrow, &zero, &nprow);
        loccA = numroc_(&k, &nb, &mycol, &zero, &npcol);
        locrB = numroc_(&k, &nb, &myrow, &zero, &nprow);
        loccB = numroc_(&n, &nb, &mycol, &zero, &npcol);
        locrC = numroc_(&m, &nb, &myrow, &zero, &nprow);
        loccC = numroc_(&n, &nb, &mycol, &zero, &npcol);

        descinit_(descA, &m, &k, &nb, &nb, &zero, &zero, &context, &(int){locrA > 1 ? locrA : 1}, &info);
        descinit_(descB, &k, &n, &nb, &nb, &zero, &zero, &context, &(int){locrB > 1 ? locrB : 1}, &info);
        descinit_(descC, &m, &n, &nb, &nb, &zero, &zero, &context, &(int){locrC > 1 ? locrC : 1}, &info);

        A = (double*)malloc(locrA * loccA * sizeof(double));
        B = (double*)malloc(locrB * loccB * sizeof(double));
        C = (double*)calloc(locrC * loccC, sizeof(double));

        srand(my_id * 100 + 1);
        random_matrix(A, locrA, loccA);
        random_matrix(B, locrB, loccB);

        double *fullA = gather_matrix(A, m, k, locrA, loccA, nb, nprow, npcol, myrow, mycol);
        double *fullB = gather_matrix(B, k, n, locrB, loccB, nb, nprow, npcol, myrow, mycol);

        if (my_id == 0) {
            print_matrix_simple("A (Global)", fullA, m, k, 10);
            print_matrix_simple("B (Global)", fullB, k, n, 10);
        }

        MPI_Barrier(MPI_COMM_WORLD);
        if (my_id == 0) start_time = MPI_Wtime();

        pdgemm_("N", "N", &m, &n, &k,
                &(double){1.0}, A, &(int){1}, &(int){1}, descA,
                B, &(int){1}, &(int){1}, descB,
                &(double){0.0}, C, &(int){1}, &(int){1}, descC,
                1, 1);

        MPI_Barrier(MPI_COMM_WORLD);
        if (my_id == 0) {
            end_time = MPI_Wtime();
            printf("Время вычисления: %.6f сек.\n", end_time - start_time);
        }

        for (int p = 0; p < numprocs; p++) {
            MPI_Barrier(MPI_COMM_WORLD);
            if (my_id == p) {
                printf("\n--- Rank %d (row=%d, col=%d) local C-block (%dx%d) ---\n", 
                       my_id, myrow, mycol, locrC, loccC);
                print_matrix_simple("Local C", C, locrC, loccC, 10);
                fflush(stdout);
            }
        }
        MPI_Barrier(MPI_COMM_WORLD);

        double *fullC = gather_matrix(C, m, n, locrC, loccC, nb, nprow, npcol, myrow, mycol);

        if (my_id == 0) {
            printf("\nПроверка результата...\n");
            double *refC = (double*)calloc(m * n, sizeof(double));
            serial_dgemm(m, n, k, fullA, fullB, refC);

            double max_diff = 0.0;
            for (int i = 0; i < m * n; i++) {
                double diff = fabs(fullC[i] - refC[i]);
                if (diff > max_diff) max_diff = diff;
            }

            printf("Максимальная ошибка: %e -> %s\n\n", max_diff, (max_diff < 1e-9 ? "OK" : "FAIL"));

            free(fullA); free(fullB); free(fullC); free(refC);
        } else {
             free(fullA); free(fullB); free(fullC);
        }

        free(A); free(B); free(C);
    } else {
        gather_matrix(NULL, m, k, 0, 0, nb, nprow, npcol, -1, -1);
        gather_matrix(NULL, k, n, 0, 0, nb, nprow, npcol, -1, -1);
        gather_matrix(NULL, m, n, 0, 0, nb, nprow, npcol, -1, -1);
    }

    MPI_Finalize();
    return 0;
}