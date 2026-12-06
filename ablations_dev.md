# Dev-only ablations (one change at a time)

| task | variant | dev_accuracy | dev_macro_f1 | note |
|---|---|---|---|---|
| wili | Core as selected (reference) | 0.9949 | 0.9950 |  |
| wili | Core + punctuation removed | 0.9929 | 0.9930 |  |
| wili | Core without L2 normalisation | 0.9949 | 0.9950 |  |
| wili | Core with WORD 1-2 grams instead of char n-grams | 0.9929 | 0.9930 |  |
| wili | Naive Bayes, Laplace alpha=1 (baseline) | 0.9828 | 0.9831 |  |
| wili | Naive Bayes, NO smoothing (alpha=0) | 0.3114 | 0.2921 | 709/989 dev texts score -inf for EVERY class |
| madar | Core as selected (reference) | 0.8910 | 0.8910 |  |
| madar | Core + yaa/taa-marbuta normalisation | 0.8872 | 0.8871 |  |
| madar | Core + punctuation removed | 0.8821 | 0.8820 |  |
| madar | Core without L2 normalisation | 0.8692 | 0.8692 |  |
| madar | Core with WORD 1-2 grams instead of char n-grams | 0.8718 | 0.8717 |  |
| madar | Naive Bayes, Laplace alpha=1 (baseline) | 0.8731 | 0.8732 |  |
| madar | Naive Bayes, NO smoothing (alpha=0) | 0.3923 | 0.3623 | 574/780 dev texts score -inf for EVERY class |
