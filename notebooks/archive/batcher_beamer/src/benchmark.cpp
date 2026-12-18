#include "batcher_core.hpp"
#include <algorithm>
#include <array>
#include <vector>
#include <random>
#include <iomanip>
#include <cstdlib>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, p;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    const int firstExp = argc > 1 ? std::atoi(argv[1]) : 10;
    const int lastExp = argc > 2 ? std::atoi(argv[2]) : 22;
    const int repeats = argc > 3 ? std::atoi(argv[3]) : 7;
    int q = 1;
    while (q < p) q *= 2;
    for (int exponent = firstExp; exponent <= lastExp; exponent += 2) {
        const int n = 1 << exponent;
        int b = 1;
        while (b < (n + p - 1) / p) b *= 2;
        std::vector<int> input, expected, global;
        if (rank == 0) {
            std::mt19937 rng(20261125);
            input.resize(n);
            for (int& v : input) v = static_cast<int>(rng() % 2000001) - 1000000;
            expected = input;
            std::sort(expected.begin(), expected.end());
            global.resize(p * b);
        }
        std::vector<int> local(b), other(b), buffer(b);
        MPIData data{local.data(), other.data(), buffer.data(), b, rank, p};
        for (int rep = -1; rep < repeats; ++rep) {
            if (rank == 0) {
                std::copy(input.begin(), input.end(), global.begin());
                std::fill(global.begin() + n, global.end(), INT_MAX);
            }
            MPI_Barrier(MPI_COMM_WORLD);
            const double t0 = MPI_Wtime();
            MPI_Scatter(global.data(), b, MPI_INT, local.data(), b, MPI_INT, 0, MPI_COMM_WORLD);
            const double t1 = MPI_Wtime();
            batcherSort(local.data(), 0, b);
            const double t2 = MPI_Wtime();
            batcherSortMPI(data, 0, q);
            const double t3 = MPI_Wtime();
            MPI_Gather(local.data(), b, MPI_INT, global.data(), b, MPI_INT, 0, MPI_COMM_WORLD);
            const double t4 = MPI_Wtime();
            std::array<double, 5> elapsed{t4-t0, t1-t0, t2-t1, t3-t2, t4-t3}, maximum{};
            MPI_Reduce(elapsed.data(), maximum.data(), 5, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
            int correct = 1;
            if (rank == 0) correct = std::equal(expected.begin(), expected.end(), global.begin());
            MPI_Bcast(&correct, 1, MPI_INT, 0, MPI_COMM_WORLD);
            if (!correct) MPI_Abort(MPI_COMM_WORLD, 11);
            if (rank == 0 && rep >= 0) {
                std::cout << n << ',' << p << ',' << b << ',' << q << ',' << rep;
                for (double value : maximum) std::cout << ',' << std::setprecision(12) << value;
                std::cout << ',' << correct << '\n' << std::flush;
            }
        }
    }
    MPI_Finalize();
}
