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
