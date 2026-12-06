# Implementation Log

**Project:** P03 – Language and Dialect Identification (CAI4201)

## 1. Project Implementation

All project code is implemented in Jupyter notebooks located in the `notebooks/` directory. Shared classes and functions are defined in `00_library.ipynb`, while separate notebooks are used for data preparation, model implementation, evaluation, analysis, and demonstration.

The main implemented components are summarised below.

| # | Component | File(s) | Implementation Description |
|---|---|---|---|
| 1 | Text Preprocessing | `00_library.ipynb` – preprocess section | Implements text cleaning and normalisation, including Unicode normalisation, HTML and URL removal, whitespace handling, digit processing, lowercasing, punctuation handling, and Arabic text normalisation. |
| 2 | Data Filtering and De-duplication | `00_library.ipynb` – preprocess and data sections | Handles empty and unsuitable texts, conflicting labels, exact duplicates, near-duplicate detection, and data leakage checks. |
| 3 | Character N-gram Extraction | `00_library.ipynb` – ngrams section | Extracts character n-grams with padding and builds the vocabulary used for text representation. |
| 4 | TF-IDF Implementation | `00_library.ipynb` – tfidf section | Implements term frequency and inverse document frequency calculations, including optional sublinear term frequency and L2 normalisation. |
| 5 | Naive Bayes Classifier | `00_library.ipynb` – naive_bayes section | Implements a Multinomial Naive Bayes classifier with Laplace smoothing for language and dialect identification. |
| 6 | Softmax and Loss Functions | `00_library.ipynb` – softmax section | Implements softmax, log-softmax, and negative log-likelihood loss for multiclass classification. |
| 7 | Model Training | `00_library.ipynb` – train section | Implements mini-batch training, Adam optimisation, L2 regularisation, early stopping, and best-checkpoint selection. |
| 8 | Evaluation and Error Analysis | `00_library.ipynb` – evaluate and error_analysis sections; `06_final_test.ipynb` | Evaluates model performance using accuracy and macro-F1, examines misclassified examples, and analyses classification errors. |
| 9 | Length and Ablation Analysis | `00_library.ipynb` – length_analysis section; `07_stretch.ipynb`; `08_ablations.ipynb` | Studies the effect of text length, dialect similarity, and different feature and preprocessing choices on model performance. |
| 10 | Prediction Demo | `00_library.ipynb` – Demo pipeline section; `10_demo.ipynb` | Combines the trained models into a pipeline that identifies the language of new text and performs Arabic dialect identification when the input is Arabic. |
| 11 | Project Documentation | `README.md`; `IMPLEMENTATION_LOG.md` | Documents the project, implementation decisions, and usage instructions. |

## 2. Project Timeline

| Stage | Activities | Status |
|---|---|---|
| 1 | Dataset collection and verification, preprocessing implementation, data splitting, and inspection of 20 examples | Completed |
| 2 | Naive Bayes baseline implementation and development-set evaluation | Completed |
| 3 | TF-IDF and Softmax implementation, hyperparameter search (17 runs per task), learning curves, and overfitting checks | Completed |
| 4 | Final test-set evaluation, error analysis, stretch experiments, and development-set ablation studies | Completed |
| 5 | README documentation and prediction demo | Completed |

## 3. Implementation Notes and Decisions

### 3.1 Data Sources

The project uses two datasets:

- **WiLI-2018:** The official dataset ZIP was downloaded in `01_download.ipynb`. The notebook verified that all 10,000 local paragraphs and their labels appeared in the official release.
- **MADAR:** The dataset files were provided as CSV files. Automatic downloading was not implemented because access requires a licence request.

WiLI-2018 is used for language identification, while MADAR is used for Arabic dialect identification.

### 3.2 Data Splitting

The datasets were re-split after preprocessing, following the course requirements. The original WiLI and MADAR splits were not used.

An 80/10/10 split was used for training, development, and testing.

For MADAR, examples sharing the same sentence ID were kept in the same split to prevent data leakage between translations of the same original sentence.

### 3.3 Label Noise

During development-set error analysis, two unusual Naive Bayes predictions were identified:

- Italian texts classified as Turkish (`ita → tur`), involving lists of Turkish players on Italian Wikipedia.
- Portuguese texts classified as English (`por → eng`), involving English reference lists on Portuguese Wikipedia.

These examples were identified as possible label noise. No additional filtering rule was introduced to avoid over-filtering the dataset. The cases were discussed in the error analysis.

### 3.4 Formatter Fix

The `to_markdown` function in the `utils` section of `00_library.ipynb` originally displayed small weight-decay values incorrectly. For example, `1e-05` was displayed as `0.0000`.

The formatter was updated to display small values using scientific notation. The tuning tables were regenerated from their CSV files. The underlying numerical results remained unchanged.

### 3.5 Development and Verification

The project components were checked during development to verify their functionality. Model performance was evaluated separately using the development and test sets. The final test-set evaluation was performed in `06_final_test.ipynb`.