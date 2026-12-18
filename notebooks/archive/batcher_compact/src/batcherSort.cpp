void batcherSort(int* vec, int left, int length) {
    if (length > 1) {
        int half = length / 2;

        batcherSort(vec, left, half);
        batcherSort(vec, left + half, half);

        oddEvenMerge(vec, left, length, 1);
    }
}
