
#include <iostream>
#include <fstream>
#include <string>
#include <climits>
#include <mpi.h>

void swap(int* vec, int i, int j) {
    int tmp = vec[i];
    vec[i] = vec[j];
    vec[j] = tmp;
}

void compareSwap(int* vec, int i, int j) {
    if (vec[i] > vec[j]) {
        swap(vec, i, j);
    }
}

void oddEvenMerge(int* vec, int left, int length, int step) {
    int doubleStep = step * 2;

    if (doubleStep < length) {
        oddEvenMerge(vec, left, length, doubleStep);
        oddEvenMerge(vec, left + step, length, doubleStep);

        for (int i = left + step; i + step < left + length; i += doubleStep) {
            compareSwap(vec, i, i + step);
        }
    }
    else {
        compareSwap(vec, left, left + step);
    }
}

void batcherSort(int* vec, int left, int length) {
    if (length > 1) {
        int half = length / 2;

        batcherSort(vec, left, half);
        batcherSort(vec, left + half, half);

        oddEvenMerge(vec, left, length, 1);
    }
}

struct MPIData {
    int* vec;
    int* other;
    int* buffer;
    int blockSize;
    int rank;
    int processCount;
};

void compareBlocks(MPIData& data, int first, int second) {
    if (first >= data.processCount || second >= data.processCount) {
        return;
    }

    if (data.rank != first && data.rank != second) {
        return;
    }

    int partner;

    if (data.rank == first) {
        partner = second;
    }
    else {
        partner = first;
    }

    MPI_Sendrecv(
        data.vec, data.blockSize, MPI_INT, partner, 0,
        data.other, data.blockSize, MPI_INT, partner, 0,
        MPI_COMM_WORLD, MPI_STATUS_IGNORE
    );

    int i;
    int j;

    if (data.rank == first) {
        i = 0;
        j = 0;

        for (int k = 0; k < data.blockSize; ++k) {
            if (i >= data.blockSize) {
                data.buffer[k] = data.other[j];
                ++j;
            }
            else if (j >= data.blockSize) {
                data.buffer[k] = data.vec[i];
                ++i;
            }
            else if (data.vec[i] <= data.other[j]) {
                data.buffer[k] = data.vec[i];
                ++i;
            }
            else {
                data.buffer[k] = data.other[j];
                ++j;
            }
        }
    }
    else {
        i = data.blockSize - 1;
        j = data.blockSize - 1;

        for (int k = data.blockSize - 1; k >= 0; --k) {
            if (i < 0) {
                data.buffer[k] = data.other[j];
                --j;
            }
            else if (j < 0) {
                data.buffer[k] = data.vec[i];
                --i;
            }
            else if (data.vec[i] >= data.other[j]) {
                data.buffer[k] = data.vec[i];
                --i;
            }
            else {
                data.buffer[k] = data.other[j];
                --j;
            }
        }
    }

    for (int k = 0; k < data.blockSize; ++k) {
        data.vec[k] = data.buffer[k];
    }
}

void oddEvenMergeMPI(MPIData& data, int left, int length, int step) {
    int doubleStep = step * 2;

    if (doubleStep < length) {
        oddEvenMergeMPI(data, left, length, doubleStep);
        oddEvenMergeMPI(data, left + step, length, doubleStep);

        for (int i = left + step; i + step < left + length; i += doubleStep) {
            compareBlocks(data, i, i + step);
        }
    }
    else {
        compareBlocks(data, left, left + step);
    }
}

void batcherSortMPI(MPIData& data, int left, int length) {
    if (length > 1) {
        int half = length / 2;

        batcherSortMPI(data, left, half);
        batcherSortMPI(data, left + half, half);

        oddEvenMergeMPI(data, left, length, 1);
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank;
    int processCount;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processCount);

    int n = 0;
    int ok = 1;

    std::ifstream file;

    if (rank == 0) {
        std::string filename;

        if (argc > 1) {
            filename = argv[1];
        }
        else {
            std::cin >> filename;
        }

        file.open(filename.c_str());

        if (!file) {
            ok = 0;
        }
        else {
            int value;

            while (file >> value) {
                ++n;
            }

            file.clear();
            file.seekg(0, std::ios::beg);
        }
    }

    MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (ok == 0 || n == 0) {
        MPI_Finalize();
        return 0;
    }

    int blockSize = n / processCount;

    if (n % processCount != 0) {
        ++blockSize;
    }

    int size = 1;

    while (size < blockSize) {
        size *= 2;
    }

    blockSize = size;

    int* vec = nullptr;

    if (rank == 0) {
        vec = new int[blockSize * processCount];

        for (int i = 0; i < n; ++i) {
            file >> vec[i];
        }

        for (int i = n; i < blockSize * processCount; ++i) {
            vec[i] = INT_MAX;
        }

        file.close();
    }

    int* local = new int[blockSize];

    MPI_Scatter(
        vec, blockSize, MPI_INT,
        local, blockSize, MPI_INT,
        0, MPI_COMM_WORLD
    );

    batcherSort(local, 0, blockSize);

    int networkSize = 1;

    while (networkSize < processCount) {
        networkSize *= 2;
    }

    int* other = new int[blockSize];
    int* buffer = new int[blockSize];

    MPIData data;

    data.vec = local;
    data.other = other;
    data.buffer = buffer;
    data.blockSize = blockSize;
    data.rank = rank;
    data.processCount = processCount;

    batcherSortMPI(data, 0, networkSize);

    MPI_Gather(
        local, blockSize, MPI_INT,
        vec, blockSize, MPI_INT,
        0, MPI_COMM_WORLD
    );

    if (rank == 0) {
        for (int i = 0; i < n; ++i) {
            if (i > 0) {
                std::cout << ' ';
            }

            std::cout << vec[i];
        }

        std::cout << '\n';
    }

    delete[] local;
    delete[] other;
    delete[] buffer;

    if (rank == 0) {
        delete[] vec;
    }

    MPI_Finalize();

    return 0;
}
