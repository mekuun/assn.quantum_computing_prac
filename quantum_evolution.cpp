#include <iostream>
#include <vector>
#include <complex>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <algorithm>
#include <mpi.h>

// --- Типы данных ---
using Complex = std::complex<double>;

// --- Объявления функций ScaLAPACK (Fortran ABI) ---
extern "C" {
    // Инициализация сетки процессов
    void Cblacs_pinfo(int*, int*);
    void Cblacs_get(int, int, int*);
    void Cblacs_gridinit(int*, const char*, int, int);
    void Cblacs_gridinfo(int, int*, int*, int*, int*);
    void Cblacs_gridexit(int);
    
    // Дескрипторы и утилиты
    void descinit_(int*, int*, int*, int*, int*, int*, int*, int*, int*, int*);
    int numroc_(int*, int*, int*, int*, int*);
    
    // Математика
    // PZHEEV - Собственные числа и вектора
    void pzheev_(char* jobz, char* uplo, int* n, Complex* a, int* ia, int* ja, int* desca, 
                 double* w, Complex* z, int* iz, int* jz, int* descz, 
                 Complex* work, int* lwork, double* rwork, int* lrwork, int* info);

    // PZGEMM - Умножение матриц
    void pzgemm_(char* transa, char* transb, int* m, int* n, int* k, 
                 Complex* alpha, Complex* a, int* ia, int* ja, int* desca, 
                 Complex* b, int* ib, int* jb, int* descb, 
                 Complex* beta, Complex* c, int* ic, int* jc, int* descc);
}

// --- Структура для удобной работы с распределенной матрицей ---
struct DistMatrix {
    int n_global;       // Глобальный размер (N)
    int m_local;        // Локальное число строк
    int n_local;        // Локальное число столбцов
    int desc[9];        // Дескриптор ScaLAPACK
    std::vector<Complex> data; // Данные (одномерный массив)
    int context;        // BLACS Context

    // Инициализация размеров и выделение памяти
    void init(int n, int nb, int ctx, int my_row, int my_col, int np_row, int np_col) {
        n_global = n;
        context = ctx;
        int zero = 0;
        
        // Вычисляем, сколько строк и столбцов хранит этот процесс
        m_local = numroc_(&n, &nb, &my_row, &zero, &np_row);
        n_local = numroc_(&n, &nb, &my_col, &zero, &np_col);
        
        // Создаем дескриптор
        int info;
        int lld = std::max(1, m_local); // Leading dimension
        descinit_(desc, &n, &n, &nb, &nb, &zero, &zero, &ctx, &lld, &info);
        
        // Выделяем память и зануляем
        data.resize(m_local * n_local);
        std::fill(data.begin(), data.end(), Complex(0,0));
    }
};

// --- Генераторы матриц ---

// 1. Единичная матрица (H = 1).
// Если H = 1, то система меняться НЕ будет.
void fillIdentity(DistMatrix& mat, int nb, int my_row, int my_col, int np_row, int np_col) {
    std::fill(mat.data.begin(), mat.data.end(), Complex(0,0));
    for (int i = 0; i < mat.n_global; ++i) {
        // Определяем координаты владельца элемента (i,i)
        int proc_r = (i / nb) % np_row;
        int proc_c = (i / nb) % np_col;

        if (my_row == proc_r && my_col == proc_c) {
            // Переводим глобальный индекс в локальный
            int l_r = (i / (nb * np_row)) * nb + (i % nb);
            int l_c = (i / (nb * np_col)) * nb + (i % nb);
            // Ставим 1
            mat.data[l_c * mat.m_local + l_r] = Complex(1.0, 0.0);
        }
    }
}

// 2. Случайная матрица (для H != 1).
// Заполняем память случайными числами. PZHEEV будет использовать только 
// нижний треугольник (uplo='L'), считая матрицу Эрмитовой.
void fillRandomHermitian(DistMatrix& mat, int my_rank) {
    srand(time(NULL) + my_rank);
    for(auto& val : mat.data) {
        double re = (double)rand() / RAND_MAX;
        double im = (double)rand() / RAND_MAX;
        val = Complex(re, im);
    }
}

// 3. Начальная матрица плотности (Rho).
// Сделаем диагональную матрицу с градиентом, чтобы видеть "профиль".
void fillInitialDensity(DistMatrix& mat, int nb, int my_row, int my_col, int np_row, int np_col) {
    std::fill(mat.data.begin(), mat.data.end(), Complex(0,0));
    
    double norm_factor = 0.0;
    // Считаем нормировку 1 + 2 + ... + N
    for(int i=0; i<mat.n_global; ++i) norm_factor += (i+1);

    for (int i = 0; i < mat.n_global; ++i) {
        int proc_r = (i / nb) % np_row;
        int proc_c = (i / nb) % np_col;

        if (my_row == proc_r && my_col == proc_c) {
            int l_r = (i / (nb * np_row)) * nb + (i % nb);
            int l_c = (i / (nb * np_col)) * nb + (i % nb);
            
            // Заполняем: (i+1) / Sum. Сумма всех элементов будет равна 1.0
            double val = (double)(i + 1) / norm_factor; 
            mat.data[l_c * mat.m_local + l_r] = Complex(val, 0.0);
        }
    }
}

// --- Утилиты анализа ---

// Подсчет следа (Trace) матрицы. Должен быть равен 1.0 всегда.
double getTrace(const DistMatrix& mat, int nb, int my_row, int my_col, int np_row, int np_col) {
    double local_sum = 0.0;
    
    for (int i = 0; i < mat.n_global; ++i) {
        int proc_r = (i / nb) % np_row;
        int proc_c = (i / nb) % np_col;

        if (my_row == proc_r && my_col == proc_c) {
            int l_r = (i / (nb * np_row)) * nb + (i % nb);
            int l_c = (i / (nb * np_col)) * nb + (i % nb);
            local_sum += mat.data[l_c * mat.m_local + l_r].real();
        }
    }
    
    double global_sum = 0;
    MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return global_sum;
}

// Сбор диагонали на 0-й процесс и вывод
void printState(const DistMatrix& mat, int step, double time, int nb, int my_row, int my_col, int np_row, int np_col, int rank) {
    // 1. Считаем Trace
    double trace = getTrace(mat, nb, my_row, my_col, np_row, np_col);

    // 2. Собираем диагональ для печати
    std::vector<double> local_diag(mat.n_global, 0.0);
    for (int i = 0; i < mat.n_global; ++i) {
        int proc_r = (i / nb) % np_row;
        int proc_c = (i / nb) % np_col;
        if (my_row == proc_r && my_col == proc_c) {
            int l_r = (i / (nb * np_row)) * nb + (i % nb);
            int l_c = (i / (nb * np_col)) * nb + (i % nb);
            local_diag[i] = std::abs(mat.data[l_c * mat.m_local + l_r]); // Abs(Diag)
        }
    }

    std::vector<double> global_diag(mat.n_global);
    MPI_Reduce(local_diag.data(), global_diag.data(), mat.n_global, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    // 3. Печать (только master-процесс)
    if (rank == 0) {
        std::cout << "Step " << step << " (t=" << time << "): ";
        std::cout << "Trace = " << trace;
        
        if (std::abs(trace - 1.0) < 1e-9) std::cout << " [OK] ";
        else std::cout << " [ERROR] ";

        std::cout << "Diag: [ ";
        int limit = std::min(mat.n_global, 8); // Выводим первые 8 элементов
        for(int i=0; i< limit; ++i) {
            std::cout << global_diag[i] << " ";
        }
        if (mat.n_global > limit) std::cout << "... ";
        std::cout << "]" << std::endl;
    }
}

// --- MAIN ---
int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    // Переменные параметров
    int N, steps, NB, use_identity_H;
    double dT;

    // --- ВВОД ПАРАМЕТРОВ ---
    if (rank == 0) {
        std::cout << "Enter Matrix Dimension (N): ";
        std::cin >> N;
        std::cout << "Enter Time Step (dT): ";
        std::cin >> dT;
        std::cout << "Enter Number of Steps (n): ";
        std::cin >> steps;
        std::cout << "Enter Block Size (NB) [recommended 32 or 64]: ";
        std::cin >> NB;
        std::cout << "Use Identity Hamiltonian (H=I)? (1 for Yes, 0 for Random): ";
        std::cin >> use_identity_H;
        
        // Валидация
        if (NB > N) NB = N;
        if (NB < 1) NB = 1;
        
        std::cout << "\nRunning simulation with: N=" << N << ", dT=" << dT 
                  << ", Steps=" << steps << ", NB=" << NB;
        if (use_identity_H) std::cout << ", H=Identity" << std::endl << std::endl;
        else std::cout << ", H=Random" << std::endl << std::endl;
    }

    // --- Рассылка параметров всем процессам (Broadcast) ---
    MPI_Bcast(&N, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&dT, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&steps, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&NB, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&use_identity_H, 1, MPI_INT, 0, MPI_COMM_WORLD);


    // --- Инициализация сетки BLACS ---
    int ictxt, np_row, np_col, my_row, my_col;
    np_row = sqrt(nprocs); 
    np_col = nprocs / np_row; 
    
    Cblacs_get(0, 0, &ictxt);
    Cblacs_gridinit(&ictxt, "R", np_row, np_col);
    Cblacs_gridinfo(ictxt, &np_row, &np_col, &my_row, &my_col);

    if (rank == 0) {
        std::cout << "MPI Grid initialized: " << np_row << "x" << np_col << std::endl;
    }

    // --- Выделение памяти под матрицы ---
    DistMatrix H, Z, U, Rho, Temp;
    H.init(N, NB, ictxt, my_row, my_col, np_row, np_col);
    Z.init(N, NB, ictxt, my_row, my_col, np_row, np_col);
    U.init(N, NB, ictxt, my_row, my_col, np_row, np_col);
    Rho.init(N, NB, ictxt, my_row, my_col, np_row, np_col);
    Temp.init(N, NB, ictxt, my_row, my_col, np_row, np_col);
    
    std::vector<double> W(N); // Собственные числа

    // --- 1. Подготовка данных ---
    
    // ВЫБОР ТИПА ГАМИЛЬТОНИАНА
    if (use_identity_H) {
        if(rank==0) std::cout << "Generating Identity Hamiltonian..." << std::endl;
        fillIdentity(H, NB, my_row, my_col, np_row, np_col); 
    } else {
        if(rank==0) std::cout << "Generating Random Hermitian Hamiltonian..." << std::endl;
        fillRandomHermitian(H, rank);
    }

    // Создаем начальное состояние Rho
    fillInitialDensity(Rho, NB, my_row, my_col, np_row, np_col);

    if(rank==0) std::cout << "Initialization complete. Calculating evolution operator..." << std::endl;

    // --- 2. Расчет U = exp(-i * H * dT) ---
    // Формула: U = Z * exp(-i * W * dT) * Z^H
    
    // А) Диагонализация H
    int lwork = -1, lrwork = -1, info=0;
    Complex wkopt; double rwkopt;
    char jobz = 'V', uplo = 'L';
    int one = 1;

    // Запрос памяти
    pzheev_(&jobz, &uplo, &N, H.data.data(), &one, &one, H.desc, 
            W.data(), Z.data.data(), &one, &one, Z.desc, 
            &wkopt, &lwork, &rwkopt, &lrwork, &info);
    
    lwork = (int)wkopt.real(); lrwork = (int)rwkopt;
    std::vector<Complex> work(lwork); std::vector<double> rwork(lrwork);

    // Вычисление
    pzheev_(&jobz, &uplo, &N, H.data.data(), &one, &one, H.desc, 
            W.data(), Z.data.data(), &one, &one, Z.desc, 
            work.data(), &lwork, rwork.data(), &lrwork, &info);

    if (info != 0 && rank == 0) std::cerr << "Error in PZHEEV: " << info << std::endl;

    // Б) Формируем U = Z
    U.data = Z.data; 

    // В) Домножаем столбцы U на фазовый множитель exp(-i * w_j * dT)
    for (int j_global = 0; j_global < N; ++j_global) {
        int proc_c = (j_global / NB) % np_col; 
        if (my_col == proc_c) {
            int j_local = (j_global / (NB * np_col)) * NB + (j_global % NB);
            Complex phase = std::exp(Complex(0, -1) * W[j_global] * dT);
            
            for (int i = 0; i < U.m_local; ++i) {
                U.data[j_local * U.m_local + i] *= phase;
            }
        }
    }

    // Г) Перемножаем: U = U(mod) * Z^H
    char transN='N', transC='C';
    Complex alpha(1,0), beta(0,0);
    
    pzgemm_(&transN, &transC, &N, &N, &N, 
            &alpha, U.data.data(), &one, &one, U.desc, 
            Z.data.data(), &one, &one, Z.desc, 
            &beta, Temp.data.data(), &one, &one, Temp.desc);
    
    U.data = Temp.data; 

    // --- 3. Временной цикл ---
    if(rank==0) std::cout << "Starting time evolution..." << std::endl;

    // Вывод начального состояния
    printState(Rho, 0, 0.0, NB, my_row, my_col, np_row, np_col, rank);

    for (int t = 1; t <= steps; ++t) {
        // Temp = U * Rho
        pzgemm_(&transN, &transN, &N, &N, &N,
                &alpha, U.data.data(), &one, &one, U.desc,
                Rho.data.data(), &one, &one, Rho.desc,
                &beta, Temp.data.data(), &one, &one, Temp.desc);
        
        // Rho = Temp * U^H
        pzgemm_(&transN, &transC, &N, &N, &N,
                &alpha, Temp.data.data(), &one, &one, Temp.desc,
                U.data.data(), &one, &one, U.desc,
                &beta, Rho.data.data(), &one, &one, Rho.desc);

        // Вывод
        printState(Rho, t, t*dT, NB, my_row, my_col, np_row, np_col, rank);
    }

    Cblacs_gridexit(ictxt);
    MPI_Finalize();
    return 0;
}