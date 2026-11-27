# Re-run of the multimodal gambling-page detector (JCMM minor revision)

This code was written in November 2026, with AI assistance, as a fresh implementation of the architecture
described in the manuscript. It is **not** the student's original training code and it did not produce the
numbers in the earlier version of the manuscript. All results come from this run.

## What it does
- Reads `prep_local/` (not included in this repository) (868 screenshots resized to 224x224, 868 OCR text files, `manifest.csv`; pages have anonymous IDs).
- Stratified 60:20:20 split (train/validation/test) with a recorded seed; the best epoch is chosen on the validation split only,
  and the test split is scored once. Word2Vec is trained on the training split only. All three models share the same split.
- Trains a text-only model, a visual-only model and the fusion model (settings in `run_experiment.py`, from the manuscript's hyperparameter table).
- Repeats for 3 seeds (42-44); early stopping with patience 10 on validation accuracy (maximum 50 epochs). Outputs go to `results/`.

## How to run (WSL, Ubuntu)
1. Open a WSL terminal and go to this folder:
   `cd "/mnt/c/Project/Online Gambling/rerun"`
2. One-time setup (needs internet):
   `bash setup_wsl.sh` (creates a Python 3.12 environment with uv)
3. Smoke test (1 seed, 2 epochs, a few minutes):
   `source ~/gambling-venv/bin/activate && python run_experiment.py --quick`
4. Full run (3 seeds, up to 50 epochs, early stopping; roughly 1.5 to 2.5 hours on a laptop CPU; you can leave it running):
   `python run_experiment.py`

## Output files (in `results/`)
- `test_predictions_seed<S>.csv`: the true and predicted label of each of the 174 test pages (the file the editor asked for)
- `split_seed<S>.csv`: which page is in train / val / test, per seed
- `metrics_seed<S>.json`: confusion counts, accuracy with exact 95% interval, precision/recall/F1, exact McNemar tests
- `metrics_all_seeds.csv`, `summary_mean_sd.csv`: all seeds and their mean and SD
- `run_log.txt`, `environment.json`: log, package versions and seeds

## Notes
- The mapping from anonymous IDs to original file names is not published (the names contain domain names).
- CPU training is not bit-for-bit repeatable on a different machine; the seeds fix the split and the initialisation.

## Data
`data/pages/` holds the 868 pages used in the experiment: each has a 224x224 JPEG of the screenshot (`<id>.jpg`) and the OCR text (`<id>.txt`),
named by anonymous ID (`g` = gambling, `c` = clean). `data/manifest.csv` lists the IDs, labels, original screenshot size and capture-file date.
Original website names were removed from the file names. The screenshots are resized copies of captures of public web pages and may show
page content; two OCR text fragments that looked like e-mail addresses were removed.
