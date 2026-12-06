# P03: Language and Dialect Identification (CAI4201 NLP)

## Authors

- Judy Mohamed
- Salma Emad
- Shahdan Hamza


Two-step pipeline for short texts:

1. **Task A, language ID**: which of 10 languages is the text in? (WiLI-2018 subset)
2. **Task B, dialect ID**: if it is Arabic, which city dialect: Cairo, Beirut, Tunis or Riyadh? (MADAR)

Both tasks use the same two models, written from scratch:

* **Baseline:** multinomial Naive Bayes on character 1-4-gram counts (log-probabilities, Laplace smoothing).
* **Core:** character n-gram TF-IDF (our own vectorizer) feeding a softmax classifier trained with our own cross-entropy and training loop.

scikit-learn is used only to split the data, compute metrics, and cross-check our code inside the tests.

---

## Results (every number is produced by the commands below)

### Baseline vs Core

The dev set was used to select the model; the test set was evaluated **once**, by `notebooks/06_final_test.ipynb`.

| Task | Model | Dev acc | Dev macro-F1 | **Test acc** | **Test macro-F1** |
|---|---|---|---|---|---|
| A: language (WiLI, 10 classes) | Naive Bayes (baseline) | 0.9828 | 0.9831 | 0.9828 | 0.9829 |
| A: language (WiLI, 10 classes) | TF-IDF + softmax (core) | 0.9949 | 0.9950 | **0.9919** | **0.9919** |
| B: dialect (MADAR, 4 classes) | Naive Bayes (baseline) | 0.8731 | 0.8732 | 0.8641 | 0.8644 |
| B: dialect (MADAR, 4 classes) | TF-IDF + softmax (core) | 0.8910 | 0.8910 | **0.8797** | **0.8796** |

On test, the Core beats the baseline on both tasks:

* **Task A:** 8 errors instead of 17, out of 989 texts.
* **Task B:** 92 errors instead of 104, out of 765 texts.

Most remaining Task A "errors" are label noise: paragraphs written in another language than their label. See [error analysis](results/error_analysis/wili_errors.md).

### More results

* Per-class precision, recall and F1: [results/final/](results/final/) (`*_test_per_class_*.csv`).
* Confusion matrices (test):
  * WiLI: [NB](results/figures/cm_nb_wili_test.png) · [Core](results/figures/cm_softmax_wili_test.png)
  * MADAR: [NB](results/figures/cm_nb_madar_test.png) · [Core](results/figures/cm_softmax_madar_test.png)
  * Dev versions are in [results/figures/](results/figures/).
* Learning curves: [WiLI](results/figures/learning_curve_wili.png) · [MADAR](results/figures/learning_curve_madar.png)
* Hyperparameter search, every run recorded: [WiLI](results/core/wili_tuning.md) · [MADAR](results/core/madar_tuning.md)
* Stretch 1, accuracy vs text length: [plot](results/figures/accuracy_vs_length.png) · [tables](results/stretch/length_analysis.md)
* Stretch 2, dialect confusion: [results/stretch/dialect_confusion.md](results/stretch/dialect_confusion.md)
* Error analysis, real test mistakes: [WiLI](results/error_analysis/wili_errors.md) 
* Dev-only ablations (punctuation, yaa/taa normalisation, no L2, no Laplace, word n-grams): [results/ablations_dev.md](results/ablations_dev.md)
* Preprocessing inspection, 20 random rows before and after: [WiLI](results/inspection/wili_examples.md) 

### Preprocessing: rows removed at each step

| dataset | step | rows before | rows after | removed |
|---|---|---|---|---|
| wili | raw rows | 10000 | 10000 | 0 |
| wili | empty or < 3 chars after cleaning | 10000 | 10000 | 0 |
| wili | script mismatch (< 50% letters in label's script) | 10000 | 9965 | 35 |
| wili | conflicting duplicates (same text, different labels; all copies dropped) | 9965 | 9965 | 0 |
| wili | exact duplicates (keep first) | 9965 | 9936 | 29 |
| wili | near duplicates: same letters ignoring punctuation/spaces/digits | 9936 | 9935 | 1 |
| wili | near duplicates: char 5-gram Jaccard >= 0.8 | 9935 | 9888 | 47 |
| madar | raw rows | 8000 | 8000 | 0 |
| madar | empty or < 3 chars after cleaning | 8000 | 8000 | 0 |
| madar | conflicting duplicates (same text, different labels; all copies dropped) | 8000 | 7834 | 166 |
| madar | exact duplicates (keep first) | 7834 | 7817 | 17 |
| madar | near duplicates: same letters ignoring punctuation/spaces/digits | 7817 | 7782 | 35 |
| madar | near duplicates: char 3-gram Jaccard >= 0.9 | 7782 | 7782 | 0 |

Every removed row is saved with its reason in `data/processed/{wili,madar}_removed.csv`.

### Final split (80/10/10, seed 42)

* **WiLI:** 7,910 / 989 / 989 texts, stratified by language.
* **MADAR:** 6,237 / 780 / 765 texts, grouped by sentence id.

The split files are in `data/splits/`, and the per-class counts are in [results/split_summary.json](results/split_summary.json).

---

## How to reproduce every number

Requirements: Python ≥ 3.10 (tested on 3.14, macOS, CPU only).

```bash
pip install -r requirements.txt
jupyter lab notebooks/          # then open each notebook and run it (Kernel > Restart & Run All)
```

**Kernel:** the notebooks must run on the Python where you installed the requirements. If Jupyter's default kernel is a different Python (you get `No module named 'torch'`), register yours once with `python3 -m ipykernel install --user --name nlp-p03` and pick **nlp-p03** in Jupyter.

All the code is in Jupyter notebooks in `notebooks/`. Run them **in order**, from 01 to 09: each stage reads the files the previous one wrote. To run them all from a terminal instead, saving the outputs into the notebooks:

```bash
cd notebooks
for nb in 0*.ipynb; do jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$nb" || break; done
```

The full run takes **about 5–6 minutes** on a laptop CPU.

| # | Notebook | What it does | Time |
|---|---|---|---|
| 0 | `00_library.ipynb` | All classes and functions (preprocessing, n-grams, TF-IDF, Naive Bayes, softmax, training, evaluation, demo pipeline). The other notebooks load it with their first code cell; you do not need to run it yourself. | ~2 s |
| 1 | `01_download.ipynb` | Downloads WiLI-2018 from Zenodo, checks that all 10,000 local paragraphs are in the official release, and checks that MADAR is present. Set `SKIP_VERIFY = True` in the last cell to avoid the 62 MB download. | ~40 s the first time |
| 2 | `02_preprocess.ipynb` | Cleans, filters and de-duplicates the data. Writes the removal table and the 20-example inspection files. | ~9 s |
| 3 | `03_split.ipynb` | Creates the one fixed split, runs the **leakage check**, and saves `data/splits/`. | ~2 s |
| 4 | `04_run_baseline.ipynb` | Naive Bayes, dev metrics, saves `models/nb_*.pt`. | ~12 s |
| 5 | `05_train_core.ipynb` | TF-IDF + softmax: 17 dev runs per task, learning curves, saves `models/softmax_*.pt`. | ~3 min |
| 6 | `06_final_test.ipynb` | **The only notebook that touches the test set.** Runs it once and saves all predictions. | ~8 s |
| 7 | `07_stretch.ipynb` | Length analysis, dialect confusion and error analysis, from the saved predictions only. | ~2 s |
| 8 | `08_ablations.ipynb` | Optional dev-only ablations. | ~1.5 min |
| 10 | `10_demo.ipynb` | The demo (see below). | ~5 s |

Every run is deterministic. Seeds are fixed in Python, NumPy and PyTorch (`set_seed` in `00_library.ipynb`, section `config`). Running the whole pipeline twice gave byte-identical splits, metrics, tuning results and ablation tables; only the wall-clock `seconds` column differed.

### Demo

Open `notebooks/10_demo.ipynb` and run it. It loads the saved models, then:

* analyses one text (edit it and re-run the cell),
* runs the prepared examples, including edge cases, with the core model and with the Naive Bayes baseline,
* offers an interactive mode: run `interactive()` in a new cell.

The demo prints the language with confidence scores. If the language is Arabic, it then runs the dialect model and prints the four dialect scores. It never crashes on odd input:

* **Empty text, digits only, emoji only:** "no linguistic content", with no guess.
* **Fewer than 3 words:** a warning.
* **Top probability below 60%:** an "uncertain" warning.
* **Mixed scripts:** a warning.
* **Under 50% of the input's n-grams seen in training** (for example Greek): an "outside the 10 languages" warning.

---

## Data and licences

Availability and licences were checked on 2026-12-03.

* **WiLI-2018** (Thoma, 2018): [Zenodo record 841984](https://zenodo.org/record/841984), licence **ODbL 1.0**. The licence was read from the Zenodo API (`license: odc-odbl`).
  * The archive is still downloadable, and `notebooks/01_download.ipynb` fetches it.
  * We use 10 languages × 1,000 paragraphs: all of WiLI's 500 train and 500 test paragraphs for each language. We re-split them ourselves.
* **MADAR** (Bouamor et al., 2018), CAMeL Lab, NYU Abu Dhabi: [download page](https://camel.abudhabi.nyu.edu/madar-parallel-corpus/).
  * Distributed under a **non-commercial research licence** that forbids redistribution and modification of the original files. It cannot be downloaded automatically.
  * We use the corpus-26 sentences for Cairo, Beirut, Tunis and Riyadh: 2,000 sentence ids × 4 cities = 8,000 rows. They are stored in `data/raw/madar/MADAR_4_dialects.csv` with columns `sentence_id,text,label,split`.
  * If the file is missing, `notebooks/01_download.ipynb` prints exactly how to create it.
  * **Do not publish `data/raw/madar/` in a public repository.**

**Reproducing Task B (MADAR):**

The MADAR dataset is not included in this repository due to its
licensing restrictions. Users must obtain the dataset separately
from the official source under the required research licence.

After obtaining it, place the prepared file at:

`data/raw/madar/MADAR_4_dialects.csv`

The preprocessing, training, evaluation, and demonstration
code for Task B is included in this repository.


### Why these 10 languages

The 10 languages are Arabic, German, English, French, Hindi, Italian, Portuguese, Russian, Spanish and Turkish.

* **Arabic** is required, so that the demo can run the full pipeline.
* **Spanish, Portuguese, Italian and French** are a group of close Romance languages that share most of their vocabulary and spelling. This is where confusion is interesting: for example, 'o tempo está ótimo' gets 18% Spanish probability in the demo.
* **German and English** are related Germanic languages that also share the Latin script with the Romance group.
* **Turkish** uses the Latin script with its own letters (ğ, ı, ş).
* **Russian (Cyrillic)** and **Hindi (Devanagari)** use different scripts. They test whether the model uses script cues and give near-perfect anchor classes.

---

## Method summary

All the code below is in `notebooks/00_library.ipynb`, one section per component.

### Preprocessing (section `preprocess`)

Preprocessing runs **before** splitting. The same `clean_text` is used for training and for the demo. It never looks at the label, so the Arabic rules are applied by character, not by label.

1. **NFC Unicode normalisation**, so each character has one encoding.
2. **Strip** HTML tags and entities, URLs, e-mails and @mentions; remove the '#' from hashtags.
3. **Remove** control characters, zero-width characters (ZWJ, ZWNJ, ZWSP), BOM and direction marks.
4. **Collapse whitespace.**
5. **Digits → a single placeholder `0`.** This applies to any script (٢٠١٩ → 0). The digit value carries no language signal, but the fact that a number was there is weak context ("0 km").
6. **Lowercase.** This affects Latin and Cyrillic; Arabic and Devanagari have no case.
7. **Punctuation is kept.** Script-specific marks (¿ ¡ « » ، ؟) are a genuine weak cue. The dev ablation confirms this: removing punctuation lowers macro-F1 by 0.2 points on WiLI and 0.9 on MADAR.

**Arabic rules:**

* **Always:** remove tashkeel and Quranic marks, remove tatweel, and map أ إ آ ٱ → ا.
* **Off by default:** yaa/alef-maqsura (ى→ي) and taa-marbuta (ة→ه) normalisation, because these spellings are dialect cues. In MADAR train, words end in ه instead of ة 46% of the time in Cairo, against 6% in Beirut and Tunis. Turning both on lowers dev macro-F1 from 0.8910 to 0.8871.
* **Persian forms (ک ی → ك ي):** normalised for MADAR only, as pure encoding variants.
  * Persian-only letters (گ پ چ ژ) and ڤ are never touched, because ڤ is used in Tunisian.
  * Task A has no Persian class, so we keep the raw codepoints there. A Persian input to the demo is then not silently turned into "Arabic-looking" text.

**Filtering and duplicates:**

* **Short texts:** we drop texts shorter than 3 characters.
* **WiLI script check:** we drop texts where fewer than 50% of the letters are in the label's script. This removed 35 rows (0.35%), such as English bibliographies on Hindi Wikipedia.
* **Conflicting duplicates:** all copies are dropped.
* **Exact duplicates:** we keep the first copy.
* **Near-duplicates:** detected in two ways:
  1. The same letters, ignoring punctuation, spaces and digits.
  2. MinHash/LSH candidates verified with the exact character-n-gram Jaccard.
* **Leakage check:** after the split, `assert_no_leakage` raises if any cleaned text or MADAR sentence id is in two splits. It runs in `03_split.ipynb`.

**MADAR group split.** MADAR is a parallel corpus: sentence id 7684 is the same English sentence translated into all four dialects. A random row split would put the Cairo version in train and the Beirut version in test, so the model could match the *content* instead of the *dialect*. We therefore split by sentence id, so all versions of a sentence share one split.

### TF-IDF (section `tfidf`, from scratch)

* **Features:** character n-grams with a boundary space added at each end. **Vocabulary and idf come from TRAIN only.** We keep n-grams with min_df ≥ 2, then the top 50,000 by train frequency. Unknown n-grams at dev/test time are ignored.
* **Term frequency:** tf = raw count, or 1 + ln(count) when sublinear tf is on.
* **Smoothed idf:** **idf(t) = ln((1 + N) / (1 + df(t))) + 1**, where N is the number of train documents and df(t) is the number of train documents containing t.
* **Weights:** w = tf · idf, then each document vector is **L2-normalised**.
* **Storage:** sparse CSR arrays, converted to torch sparse COO tensors for training.
* **Tests:** the values match sklearn's `TfidfVectorizer(analyzer="char", smooth_idf=True, norm="l2")` to floating-point precision.

### Models

* **Naive Bayes** (section `naive_bayes`):
  * **Prior:** log P(c) = log(N_c / N).
  * **Likelihood:** log P(t|c) = log((count(t,c) + 1) / (total_count(c) + |V|)).
  * **Prediction:** argmax of log P(c) + Σ count(t,d) · log P(t|c), computed in log space.
* **Softmax** (sections `softmax` and `train`):
  * **Model:** z = xWᵀ + b.
  * **Loss:** our own log-softmax with max subtraction, then NLL. It is tested against `F.cross_entropy`, including its gradients.
  * **Training:** Adam, mini-batches of 64, an explicit L2 penalty λ·½‖W‖², early stopping on dev macro-F1 (patience 5), and the best checkpoint restored.

**Selected settings** (dev macro-F1):

| Task | n-grams | Vocabulary | tf | Optimizer | Best epoch |
|---|---|---|---|---|---|
| WiLI | char 1-3 | 50k | sublinear | lr 0.01, wd 1e-5 | 3 |
| MADAR | char 1-4 | 26,520 after min_df | raw | lr 0.01, wd 0 | 9 |

---

## Repository layout

```
data/raw/{wili,madar}/     original files (WiLI zip in data/raw/wili/zenodo/)
data/processed/            cleaned data + removed rows with reasons
data/splits/               the fixed train/dev/test split (id, group, label, text)
notebooks/00_library.ipynb all classes and functions: config, utils, ngrams, preprocess, data, tfidf,
                           naive_bayes, softmax, train, evaluate, length_analysis, error_analysis, demo
notebooks/01 … 08          one notebook per pipeline stage, run in order
notebooks/10_demo.ipynb    the demo
models/                    saved NB parameters, TF-IDF vocab+idf, softmax weights
results/                   metrics (json/csv/md), figures/, error_analysis/, stretch/, inspection/
IMPLEMENTATION_LOG.md      wrote what + the test for each component
```

## References

* M. Thoma. *The WiLI benchmark dataset for written language identification.* arXiv:1801.07779, 2018.
* H. Bouamor et al. *The MADAR Arabic Dialect Corpus and Lexicon.* LREC 2018.
