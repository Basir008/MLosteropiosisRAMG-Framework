#!/usr/bin/env bash
#
# Osteoporosis multimodal framework — Kaggle T4 notebook setup checklist.
#

cat <<'INSTRUCTIONS'
================================================================================
Kaggle T4 GPU (16 GB) — step-by-step setup
================================================================================
1. Create your Kaggle account (https://www.kaggle.com/) and verify your phone
   number under Account settings (required to enable GPU notebooks).

2. Add the dataset: open Kaggle Datasets, search for
   "knee-x-ray-osteoporosis-database" (or "orvile/knee-x-ray-osteoporosis-database")
   and click "Download" / add it to your notebook’s data inputs.

3. Create a new notebook: go to https://www.kaggle.com/code → New Notebook.
   In the notebook settings (right panel), set Accelerator to "GPU T4 x2"
   (or single T4 if that is the only available free option).

4. Attach the dataset: in the notebook editor, click "+ Add data", search for
   the knee X-ray osteoporosis database, and Add it. Note the mount path
   (typically /kaggle/input/knee-x-ray-osteoporosis-database).

5. Upload this repository’s notebooks/kaggle_train.ipynb (or paste its cells
   manually). Edit the git clone URL to your GitHub repository.

6. Session options: ensure the notebook uses a GPU session and enough
   persistence for /kaggle/working (cache, checkpoints, mlruns).

7. Run all cells top to bottom: install dependencies, link paths, precompute
   radiomics once, train, evaluate.

8. Before the session ends, download artifacts from /kaggle/working/:
   checkpoints/, results/, mlruns/, and optional cache/ via Kaggle UI or zip.
================================================================================
INSTRUCTIONS
