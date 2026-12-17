# CODEX HANDOFF — TDF-004: BreastDM 2D multi-model comparison (milestones M0–M4) — with amendments A1 and A2

Specification: **TDF-004**, frozen and approved by the user on 8 Dec 2026 (13:55).
Author: Claude (technical authority). Implementer: Codex. Project owner: the user.
Full specification (bilingual): `TDF-004_multimodel_comparison_FROZEN.docx`.
Code: the files in section 8, identical to `seg2d_tdf004_TDF-004.zip` with the four files of
`TDF-004_A1-A2.zip` applied (8 Dec 2026 evening: `s4lib\pretrained.py`, `fetch_weights.py`,
`tests\test_tdf004.py` for A1; `sanity_overfit.py` for A2). A1 corrects the ResNet-50 acceptance values only: the real torchvision file has
267 tensors (old format without the 53 BatchNorm `num_batches_tracked` counters), not 320. No change to
models, data, recipe, evaluation or test rules.
A2 (same evening, after Claude's final review) relaxes two STOP thresholds that could stop the night run
for no real fault: STEP 4 sanity Dice ≥ 0.20 (was 0.50) and STEP 7 probe time ≤ 900 s per epoch (was 600 s).
Also no change to models, data, recipe, evaluation or test rules.

**The user wants this to run to the end without them.** Do STEPs 0–6 yourself, check every acceptance
value, then start `run_all.bat` (STEP 7) and end the session. The batch file trains all six models,
evaluates them on validation, and, only if every run finished, tests every model ONCE and writes the
comparison tables. If any STEP 0–6 check fails: STOP and report (section 6); do not work around it.

**Already verified by Claude** (Linux, CPU, Python 3.13, torch 2.9.1+cpu, torchvision 0.24.1, pandas 3.0):
- Swin-Unet re-implementation vs the official HuCaoFighting/Swin-Unet code: same 238 state-dict keys,
  identical outputs (max difference 0.0) in eval and train mode.
- UNeXt re-implementation vs the BreastDM authors' `archs.py` (class UNext): same 101 keys, identical
  outputs (max difference 0.0).
- The real Swin-T file (SHA-256 below) loads with `weights_only=True`: 190 tensors; the official Swin-Unet
  loading rule loads 217 tensors (130 encoder, 87 mirrored decoder), 0 shape mismatches, 21 decoder-only
  tensors stay random.
- A1: an old-format ResNet-50 file (267 tensors, no BatchNorm counters, no metadata) loads with strict=True
  into the dilated backbone; all 53 counters stay 0; fetch_weights.py now performs this real loading at STEP 2.
- Unit tests 14/14; the whole pipeline on fake data (six runs, validation, E0, test cache with the duplicate
  exclusion, test once, second test refused, comparison tables, resume after a kill, test lock).
**Not verified:** Windows, CUDA, AMP, the real ResNet-50 file (my sandbox cannot reach download.pytorch.org),
real data, real timing and memory — that is what STEPs 0–6 check.

---

## 1. What TDF-004 does

| Item | Frozen value |
|---|---|
| Question | How do CNN, light CNN+MLP and Transformer segmentation networks compare on BreastDM 2D, with and without ImageNet pretraining, under ONE identical pipeline? |
| Runs | **U1** U-Net (scratch) · **T1** UNeXt (scratch) · **T2** Swin-Unet (ImageNet Swin-T) · **T3** DeepLabV3-R50 (ImageNet ResNet-50) · **T4** DeepLabV3-R50 (scratch) · **T5** Swin-Unet (scratch). **E0** = TDF-002 R2 best.pt (old recipe) is evaluated only. |
| Data | TDF-002 cache, read-only: every (slice, sequence) image of the 17 sequences = one 1-channel 224 × 224 sample with its own mask; 20,346 train / 1,989 val images; training augmentation scale 0.9–1.1 + crop/pad + h-flip; normalisation with the TDF-002 train mean/std |
| Input of pretrained-style models | DeepLabV3 and Swin-Unet repeat the grey image to 3 channels inside the model (both versions, scratch and ImageNet) |
| Recipe (all runs) | SGD lr 0.01, momentum 0.9, wd 1e-4; 1 warm-up epoch then poly 0.9 to 0 at epoch 40 (per batch); max 40 epochs; batch 16 (drop_last); BCE + Dice; AMP; seed 42; 4 workers |
| Checkpoint | best.pt = highest validation patient-macro Dice (369, all 17 sequences) |
| Late early stopping | never before epoch 30; from epoch 30, stop when 5 epochs have passed without a new best |
| Safety stop | validation patient Dice < 0.05 at epoch 10 → training ends, the run is kept as a (failed-to-learn) result |
| Metrics | A: patient-macro Dice at 369 (primary); B: paper-style DSC, mIoU, PPV at 224; both for all 17 sequences and for SUB2 images only |
| Test (M4) | after ALL six runs finished: test cache (6,851 − 2 duplicate images = 6,849), each of E0, U1, T1–T5 evaluated ONCE; never recomputed |
| Downloads | exactly two files (section 3, STEP 2) |

## 2. Hard rules (non-negotiable)

1. **TEST IS LOCKED.** Never pass `--test-key` yourself. The key is used ONLY inside the last block of
   `run_all.bat`, which runs after every training run has finished (released by Claude in this handoff).
   The fake-data STEP 3 uses the key only on `outputs\_fake` (fake test images), exactly as written.
2. **Read-only:** `D:\Rice_Sci\BreaDM`, `D:\Rice_Sci\code\manifests`, `D:\Rice_Sci\code\seg2d`,
   `D:\Rice_Sci\code\seg2d_tdf002` (including `cache` and `outputs\runs\R2\best.pt`),
   `D:\Rice_Sci\code\seg2d_tdf003`. Write only inside `D:\Rice_Sci\code\seg2d_tdf004\`.
3. **No installs. Downloads: only the two weight files of STEP 2**, from the two URLs given, by
   `fetch_weights.py`. torch, torchvision, numpy, pandas, Pillow, matplotlib from `transparent-unet` only.
4. **Copy the reference code exactly** (section 8). Do not refactor, rename or "improve". If something
   fails: STOP and report (section 6).
5. **Do not change frozen values** on the command line except where a STEP says so.
6. **Keep failures and logs.** Never delete a run folder to hide a failed attempt.
7. **One GPU job at a time.** If any other training uses the GPU, STOP before STEP 4 and report; do not
   stop the other job yourself.
8. Every command runs from `D:\Rice_Sci\code\seg2d_tdf004` in `transparent-unet`
   (`conda activate transparent-unet` then `cd /d D:\Rice_Sci\code\seg2d_tdf004`). If `import s4lib`
   fails, `set PYTHONPATH=D:\Rice_Sci\code\seg2d_tdf004` (allowed adaptation; note it in the deviations file).
9. Save every console output to `outputs\m_logs\stepN_console.txt`.

## 3. Folder layout

```
D:\Rice_Sci\code\seg2d_tdf004\
├── CODEX_HANDOFF_TDF-004.md      (this file)
├── fetch_weights.py              STEP 2: download + check the two weight files
├── build_cache.py                M4 test cache (and fake data)
├── sanity_overfit.py             STEP 4: can each new model learn 32 images?
├── train.py                      probes (STEP 6) and the six runs
├── evaluate.py                   validation; test ONCE at M4
├── compare.py                    comparison tables
├── run_all.bat                   M2 + M3 + M4 in one resumable window
├── s4lib\  __init__.py common.py data.py losses.py metrics.py engine.py pretrained.py
│   └── models\  __init__.py unet.py unext.py deeplab.py swin_unet.py
├── tests\  __init__.py make_fake.py test_tdf004.py
├── weights\                      (STEP 2: 2 files + weights_manifest.json, ~212 MB)
├── cache_test\                   (M4 only, ~1.6 GB)
└── outputs\  m_logs\  probes\  runs\  _fake\
```

The two weight files:

| File | URL | Check |
|---|---|---|
| `swin_tiny_patch4_window7_224.pth` | https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_tiny_patch4_window7_224.pth | 114,342,173 bytes; SHA-256 `9f71c168d837d1b99dd1dc29e14990a7a9e8bdc5f673d46b04fe36fe15590ad3` |
| `resnet50-0676ba61.pth` | https://download.pytorch.org/models/resnet50-0676ba61.pth | 102,530,333 bytes; SHA-256 `0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a` (A1); 267 tensors (no BatchNorm counters), fc 1000 × 2048 |

## 4. Steps

**STEP 0 — files and inputs.** Create the files of section 8 exactly (or unzip the zip; the contents are
identical). `run_all.bat` must have Windows (CRLF) line endings. Check:
```
python -c "import s4lib.engine, s4lib.models, fetch_weights, build_cache, sanity_overfit, train, evaluate, compare; print('imports ok')"
python -c "import os; from s4lib.common import TDF002_CACHE, TDF002_STATS, TDF001_INDEX, E0_CKPT; [print(p, os.path.exists(p)) for p in (TDF002_CACHE, TDF002_STATS, TDF001_INDEX, E0_CKPT)]"
python build_cache.py --split test --check-exclusions 1
```
The last command reads only index rows and the SHA-256 of the 2 duplicate test files (no image is
decoded, no key needed — the same kind of check as TDF-002 M0).
Accept: `imports ok`; four lines ending in `True`; `test rows in index: 6851; TEST_EXCLUDE rows found and
byte-identical: 2; test images after exclusion: 6849` and `exclusion check: PASS`. If `D:\Rice_Sci\code` is a git repository: add
`seg2d_tdf004/weights/`, `seg2d_tdf004/cache_test/` and `seg2d_tdf004/outputs/` to `.gitignore` and commit the code.

**STEP 1 — unit tests (no data, CPU is fine, ~1 minute).** `python -m tests.test_tdf004`
Accept: `14/14 tests passed`.

**STEP 2 — the two weight files.** `python fetch_weights.py`
Accept: both file lines end in `-> OK`, followed by these loading lines (each file is loaded into its real model):
`loading: n_checkpoint 190, n_loaded 217, n_loaded_encoder 130, n_loaded_decoder 87, n_shape_mismatch 0, n_model_keys_not_loaded 21`
and `loading: n_checkpoint 267, n_loaded 265, n_bn_counters_not_in_file 53`; the last line is `weights: PASS`;
`weights\weights_manifest.json` says `"result": "PASS"`.
If a download fails (network/proxy): STOP and report. The user may then download the same two URLs with a
browser into `weights\`; afterwards run `python fetch_weights.py --check-only 1` (accept as above).

**STEP 3 — whole pipeline on fake data (CPU or GPU, about 5–15 minutes).** Uses the real weight files.
```
python -m tests.make_fake --out outputs\_fake
python build_cache.py --split train --index-csv outputs\_fake\index.csv --cache-dir outputs\_fake\cache --no-count-check 1
python build_cache.py --split val --index-csv outputs\_fake\index.csv --cache-dir outputs\_fake\cache --no-count-check 1
python train.py --run T1 --run-dir outputs\_fake\runs\T1 --cache-dir outputs\_fake\cache --max-epochs 2 --max-train-batches 3 --subset-val 16 --batch-size 4 --num-workers 2 --no-count-check 1
python train.py --run U1 --run-dir outputs\_fake\runs\U1 --cache-dir outputs\_fake\cache --max-epochs 2 --max-train-batches 3 --subset-val 16 --batch-size 4 --num-workers 2 --no-count-check 1
python train.py --run T2 --run-dir outputs\_fake\runs\T2 --cache-dir outputs\_fake\cache --max-epochs 2 --max-train-batches 3 --subset-val 16 --batch-size 4 --num-workers 2 --no-count-check 1
python train.py --run T5 --run-dir outputs\_fake\runs\T5 --cache-dir outputs\_fake\cache --max-epochs 2 --max-train-batches 3 --subset-val 16 --batch-size 4 --num-workers 2 --no-count-check 1
python train.py --run T3 --run-dir outputs\_fake\runs\T3 --cache-dir outputs\_fake\cache --max-epochs 2 --max-train-batches 3 --subset-val 16 --batch-size 4 --num-workers 2 --no-count-check 1
python train.py --run T4 --run-dir outputs\_fake\runs\T4 --cache-dir outputs\_fake\cache --max-epochs 2 --max-train-batches 3 --subset-val 16 --batch-size 4 --num-workers 2 --no-count-check 1
python evaluate.py --run T1 --split val --runs-dir outputs\_fake\runs --cache-dir outputs\_fake\cache --stats outputs\_fake\cache\norm_stats.json --num-workers 2 --no-count-check 1
python evaluate.py --run U1 --split val --runs-dir outputs\_fake\runs --cache-dir outputs\_fake\cache --stats outputs\_fake\cache\norm_stats.json --num-workers 2 --no-count-check 1
python evaluate.py --run T2 --split val --runs-dir outputs\_fake\runs --cache-dir outputs\_fake\cache --stats outputs\_fake\cache\norm_stats.json --num-workers 2 --no-count-check 1
python evaluate.py --run T5 --split val --runs-dir outputs\_fake\runs --cache-dir outputs\_fake\cache --stats outputs\_fake\cache\norm_stats.json --num-workers 2 --no-count-check 1
python evaluate.py --run T3 --split val --runs-dir outputs\_fake\runs --cache-dir outputs\_fake\cache --stats outputs\_fake\cache\norm_stats.json --num-workers 2 --no-count-check 1
python evaluate.py --run T4 --split val --runs-dir outputs\_fake\runs --cache-dir outputs\_fake\cache --stats outputs\_fake\cache\norm_stats.json --num-workers 2 --no-count-check 1
python evaluate.py --run E0 --split val --runs-dir outputs\_fake\runs --cache-dir outputs\_fake\cache --stats outputs\_fake\cache\norm_stats.json --ckpt outputs\_fake\runs\U1\best.pt --num-workers 2 --no-count-check 1
python compare.py --split val --runs-dir outputs\_fake\runs --out-dir outputs\_fake
python build_cache.py --split test --test-key I-AM-AT-M4 --index-csv outputs\_fake\index.csv --cache-dir outputs\_fake\cache_test --no-count-check 1
python evaluate.py --run T1 --split test --test-key I-AM-AT-M4 --runs-dir outputs\_fake\runs --cache-dir outputs\_fake\cache_test --stats outputs\_fake\cache\norm_stats.json --num-workers 2 --no-count-check 1
python evaluate.py --run U1 --split test --test-key I-AM-AT-M4 --runs-dir outputs\_fake\runs --cache-dir outputs\_fake\cache_test --stats outputs\_fake\cache\norm_stats.json --num-workers 2 --no-count-check 1
python evaluate.py --run T2 --split test --test-key I-AM-AT-M4 --runs-dir outputs\_fake\runs --cache-dir outputs\_fake\cache_test --stats outputs\_fake\cache\norm_stats.json --num-workers 2 --no-count-check 1
python evaluate.py --run T5 --split test --test-key I-AM-AT-M4 --runs-dir outputs\_fake\runs --cache-dir outputs\_fake\cache_test --stats outputs\_fake\cache\norm_stats.json --num-workers 2 --no-count-check 1
python evaluate.py --run T3 --split test --test-key I-AM-AT-M4 --runs-dir outputs\_fake\runs --cache-dir outputs\_fake\cache_test --stats outputs\_fake\cache\norm_stats.json --num-workers 2 --no-count-check 1
python evaluate.py --run T4 --split test --test-key I-AM-AT-M4 --runs-dir outputs\_fake\runs --cache-dir outputs\_fake\cache_test --stats outputs\_fake\cache\norm_stats.json --num-workers 2 --no-count-check 1
python evaluate.py --run E0 --split test --test-key I-AM-AT-M4 --runs-dir outputs\_fake\runs --cache-dir outputs\_fake\cache_test --stats outputs\_fake\cache\norm_stats.json --ckpt outputs\_fake\runs\U1\best.pt --num-workers 2 --no-count-check 1
python evaluate.py --run T2 --split test --test-key I-AM-AT-M4 --runs-dir outputs\_fake\runs --cache-dir outputs\_fake\cache_test --stats outputs\_fake\cache\norm_stats.json --num-workers 2 --no-count-check 1
python compare.py --split test --runs-dir outputs\_fake\runs --out-dir outputs\_fake
```
These `--test-key` uses read only the FAKE test images in
`outputs\_fake`; they are part of this step and allowed.
Accept:
- caches report `images: 100` (train) and `images: 68` (val); the fake test cache reports `images: 66`
  and `duplicate images dropped (TEST_EXCLUDE): 2`;
- each of the six runs prints `done (completed) at epoch 2`; T2's `init_report.json` has `n_loaded 217,
  n_loaded_encoder 130, n_loaded_decoder 87, n_shape_mismatch 0`; T3's has `n_checkpoint 267, n_loaded 265,
  n_bn_counters_not_in_file 53`;
- every evaluate prints an `all 17 sequences` line (68 images val, 66 images test);
- the second T2 test command prints `already tested once ... -> not repeated`;
- `outputs\_fake\compare_val.md` and `compare_test.md` exist and list E0, U1, T1, T2, T5, T3, T4.
The Dice values are meaningless (3 training steps) — record them, do not act on them.
`--num-workers 2` checks that DataLoader workers start on Windows.

**STEP 4 — sanity over-fit of the three new architectures (GPU, about 5–10 minutes).**
```
python sanity_overfit.py --model unext
python sanity_overfit.py --model swin_unet
python sanity_overfit.py --model deeplabv3
```
Accept: each last line ends with `PASS` (Dice at 224 on the 32 training images ≥ 0.20; amendment A2 — a broken
model stays near 0). Record the Dice of each model. On FAIL: STOP, do not tune.

**STEP 5 — E0 reproduces TDF-002 on validation (GPU, about 1 minute).** `python evaluate.py --run E0 --split val`
Accept: `all 17 sequences: patient Dice` between 0.636 and 0.639 (TDF-002 R2: 0.6372) and
`SUB2 only: patient Dice` between 0.709 and 0.713 (TDF-003: 0.7110), `1989 images, 19 patients`.
This proves that this folder reads the cache and computes the metrics exactly like TDF-002/003.

**STEP 6 — 2-epoch probes (GPU, about 25 minutes).** Epoch 1 includes Windows worker start-up, so the
release rule uses epoch 2.
```
python train.py --run T1 --run-dir outputs\probes\T1 --max-epochs 2
python train.py --run T2 --run-dir outputs\probes\T2 --max-epochs 2
python train.py --run T3 --run-dir outputs\probes\T3 --max-epochs 2
```
While the T3 probe trains, run `nvidia-smi` once and save its output.
Accept for each probe: `train 20346 images, val 1989 images`, `1271 steps/epoch`, `log.csv` has 2 rows with
finite train_loss, `summary.json` exists; T2 `init_report.json` = 217 / 130 / 87 / 0 mismatches,
T3 `init_report.json` n_checkpoint 267, n_loaded 265, n_bn_counters_not_in_file 53; parameters T1 253,417, T2 27,168,132, T3 39,633,729.
Record for each probe, epoch 2: train_seconds, val_seconds, peak_mem_mb, A_dice_patient.
No Dice target for 2 epochs.

**STEP 7 — release rule for the full run (M2 + M3 + M4).**
Start it yourself ONLY IF all of: STEPs 0–6 accepted; no other GPU job running; for EACH probe,
epoch-2 train_seconds + val_seconds ≤ 900 and peak_mem_mb ≤ 7000 (amendment A2: 900 s instead of 600 s;
Claude's estimate for T3 is about 460–500 s, U-Net 112 s, Swin-Unet 2–4 min, UNeXt about 1 min). Then:
```
start "tdf004" cmd /k run_all.bat
```
Wait about 3 minutes and check that `outputs\runs\tdf004_console.txt` contains
`T1 (unext, scratch): train 20346 images, val 1989 images`. Report that it has started and **end the
Codex session**. Do not wait for the runs (about 10–20 hours). Otherwise STOP and return the package
without starting. (The probe folders are separate; run_all.bat starts every run from epoch 1.)

**Do not**: run `--test-key` outside STEP 3's fake commands, build the real test cache yourself, delete
anything under `outputs\runs` after an interruption (just run `run_all.bat` again: finished runs are skipped,
interrupted runs continue, and existing test results are never recomputed).

## 5. What run_all.bat does (for the report)

1. Trains T1, U1, T2, T5, T3, T4 in this order; after each finished run, evaluates its best.pt on validation.
   A run that fails (exception) is recorded and the next run starts.
2. Evaluates E0 on validation; writes `outputs\compare_val.md/.csv`.
3. If every run finished (completed, late_stop or safety_stop): builds `cache_test` (6,849 images; the
   2 identical images of BreaDM-Be-2102 slice 29, VIBRANT+C4 and +C5, are dropped), evaluates E0, U1,
   T1, T2, T5, T3, T4 ONCE on test, writes `outputs\compare_test.md/.csv`, prints `FINISHED`.
   If any run failed: the test set is NOT touched; the window prints `NOT TESTED` (send the console to Claude).

## 6. STOP rules

Stop the affected step and report, without working around it, if: a script prints `STOP` or raises an
exception; any count, parameter number or loading count differs from the acceptance values; a unit test
fails; a sanity check prints FAIL; a weight file fails its check; CUDA runs out of memory at batch 16 (do
NOT lower the batch size); an import fails or a package would have to be installed; a DataLoader worker
fails to start on Windows; a probe breaks the STEP 7 time or memory rule.
Report: exact command, full console output, file and line, the smallest fix you see, and whether that fix
changes the method.

## 7. Return package

Now (after STEP 7): `DEVIATIONS_FROM_SPECIFICATION.md` ("none" if none); `outputs\m_logs\step0…step6_console.txt`;
`weights\weights_manifest.json`; `outputs\_fake\compare_val.md`, `compare_test.md`;
`outputs\m_logs\overfit_unext.csv`, `overfit_swin_unet.csv`, `overfit_deeplabv3.csv`;
`outputs\runs\E0\eval_val\summary.json`; for each probe T1, T2, T3: `config.json`, `init_report.json`,
`log.csv`, `summary.json`; the `nvidia-smi` output; git commit ID if any.

For the user, after the window prints `FINISHED` (no Codex needed): `outputs\compare_val.md`,
`outputs\compare_test.md`, `outputs\runs\tdf004_console.txt`, and for each run U1, T1–T5:
`config.json`, `init_report.json`, `log.csv`, `summary.json`, `eval_val\summary.json`, `eval_test\summary.json`.

While it runs: progress is `outputs\runs\<run>\log.csv` (one row per epoch). After a power cut, sleep
or a closed window: start `run_all.bat` again the same way. If the window says `STOPPED WITH AN ERROR` or
`NOT TESTED`: do not restart; send `outputs\runs\tdf004_console.txt` to Claude.

---

## 8. Reference code (canonical — copy exactly)


### 8.1 `s4lib\__init__.py`

```python
"""BreastDM 2D multi-model segmentation comparison library (TDF-004)."""
```

### 8.2 `s4lib\common.py`

```python
"""Shared constants and helpers for TDF-004 (BreastDM 2D multi-model comparison).

Every script imports its constants from here, so each value is defined once.

Data pipeline = TDF-002 (E0): every (slice, sequence) image of the 17 DCE sequences is one
1-channel 224 x 224 sample with its OWN mask. Train/val images come from the TDF-002 cache
(read-only). The test cache is built by this folder's build_cache.py at milestone M4 only.
"""
import hashlib
import json
import os
import random
import re
import sys

import numpy as np
import pandas as pd

SPEC = 'TDF-004'
SEQUENCES = (['VIBRANT'] + [f'VIBRANT+C{i}' for i in range(1, 9)]
             + [f'SUB{i}' for i in range(1, 9)])           # 17 sequences
ORIG_SIZE = 369            # every released slice is 369 x 369
NET_SIZE = 224             # paper: 1 x 224 x 224 for 2D methods
SEED = 42

# ------------------------------------------------------------------ paths (relative to seg2d_tdf004)
TDF002_CACHE = os.path.join('..', 'seg2d_tdf002', 'cache')               # train/val cache, READ-ONLY
TDF002_STATS = os.path.join(TDF002_CACHE, 'norm_stats.json')             # mean/std of 224 train images
TDF001_INDEX = os.path.join('..', 'seg2d', 'outputs', '01_index', 'index.csv')  # READ-ONLY
E0_CKPT = os.path.join('..', 'seg2d_tdf002', 'outputs', 'runs', 'R2', 'best.pt')  # READ-ONLY
TEST_CACHE = 'cache_test'
WEIGHTS_DIR = 'weights'
RUNS_DIR = os.path.join('outputs', 'runs')

# ------------------------------------------------------------------ expected counts
# TDF-002 cache (after removing release copies and the 88 cross-sequence duplicates of train)
EXPECTED_IMAGES = {'train': 20346, 'val': 1989, 'test': 6849}
EXPECTED_PATIENTS = {'train': 166, 'val': 19, 'test': 47}
# Test: 6,851 indexed images minus the 2 byte-identical images of one test slice (found in the
# TDF-002 M0 check). Both copies are excluded, exactly as both copies were excluded in train.
TEST_EXCLUDE = (('BreaDM-Be-2102', 'VIBRANT+C4', 29), ('BreaDM-Be-2102', 'VIBRANT+C5', 29))

# ------------------------------------------------------------------ runs of TDF-004
# model: key of s4lib.models.MODELS;  init: 'scratch' or 'imagenet'
RUNS = {
    'U1': dict(model='unet', init='scratch'),
    'T1': dict(model='unext', init='scratch'),
    'T2': dict(model='swin_unet', init='imagenet'),
    'T3': dict(model='deeplabv3', init='imagenet'),
    'T4': dict(model='deeplabv3', init='scratch'),
    'T5': dict(model='swin_unet', init='scratch'),
}
TRAIN_ORDER = ('T1', 'U1', 'T2', 'T5', 'T3', 'T4')      # fast runs first, DeepLabV3 last
# E0 = TDF-002 run R2 (paper reproduction, old recipe with early stopping); evaluated only.
REFERENCE_RUNS = {'E0': dict(model='unet', init='scratch', ckpt=E0_CKPT)}
REPORT_ORDER = ('E0', 'U1', 'T1', 'T2', 'T5', 'T3', 'T4')

# ------------------------------------------------------------------ test lock
# TEST IS LOCKED until milestone M4. Reading it needs this exact key. In TDF-004 the key is
# used ONLY by the last block of run_all.bat, after every training run has finished.
OPEN_SPLITS = ('train', 'val')
TEST_KEY = 'I-AM-AT-M4'

PID_RE = re.compile(r'BreaDM-(Be|Ma)-(\d+)', re.IGNORECASE)
STEM_RE = re.compile(r'^p-(\d+)$')


def norm_pid(text):
    """Return canonical 'BreaDM-Be-1234' / 'BreaDM-Ma-1234', or None."""
    m = PID_RE.search(str(text))
    if not m:
        return None
    cls = 'Be' if m.group(1).lower() == 'be' else 'Ma'
    return f'BreaDM-{cls}-{m.group(2)}'


def assert_split_open(split, test_key=''):
    """Raise unless the split may be read. Test needs test_key == TEST_KEY (milestone M4)."""
    if split in OPEN_SPLITS:
        return
    if split == 'test' and test_key == TEST_KEY:
        return
    raise RuntimeError(f'TEST IS LOCKED: split {split!r} may not be read before milestone M4.')


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def stop(msg):
    """Print a STOP line (the handoff's signal for Codex to stop and report) and exit."""
    sys.exit(f'STOP: {msg}')


def read_index(index_csv):
    """TDF-001 index (read-only): one row per (patient, sequence, slice) image."""
    return pd.read_csv(index_csv)
```

### 8.3 `s4lib\data.py`

```python
"""Resizing, augmentation and the cached dataset for TDF-004 (identical to TDF-002).

Pre-processing (identical for every split; done once when a cache is built):
  image : PIL greyscale uint8 369 x 369 -> PIL bilinear resize to 224 x 224 -> uint8
  mask  : PIL greyscale -> value > 127 -> {0, 255} -> PIL bilinear resize to 224 x 224
          -> value > 127 -> {0, 1}            (= threshold 0.5 on the 0..1 scale)
Training-only augmentation (output stays 224 x 224), in this order:
  1. random scale s ~ Uniform(0.9, 1.1); image and mask resized 224 -> S = round(224 s)
     with the same bilinear rule as above (mask thresholded at 0.5 again)
  2. S > 224: random 224 x 224 window;  S < 224: placed at a random position on a
     224 x 224 canvas of zeros (image 0 = black, mask 0 = background)
  3. horizontal flip with probability 0.5 (image and mask together). No vertical flip.
Then x = (v / 255 - mean) / std  with mean, std of the 224 TRAINING images (TDF-002
norm_stats.json, the same file for every split and every model).
Every model receives the same 1-channel tensor; models that need 3 channels repeat it inside
the model (s4lib.models).
Random numbers come from torch, i.e. from the DataLoader worker's seeded generator.
"""
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from .common import NET_SIZE, ORIG_SIZE, assert_split_open, load_json

SCALE_MIN, SCALE_MAX = 0.9, 1.1
HFLIP_P = 0.5


def read_image(path):
    """JPEG -> uint8 (369, 369) greyscale."""
    a = np.asarray(Image.open(path).convert('L'), dtype=np.uint8)
    if a.shape != (ORIG_SIZE, ORIG_SIZE):
        raise ValueError(f'expected {(ORIG_SIZE, ORIG_SIZE)}, got {a.shape} for {path}')
    return a


def read_mask(path):
    """PNG -> uint8 (369, 369) in {0, 1} using threshold 0.5 (value > 127)."""
    a = np.asarray(Image.open(path).convert('L'), dtype=np.uint8)
    if a.shape != (ORIG_SIZE, ORIG_SIZE):
        raise ValueError(f'expected {(ORIG_SIZE, ORIG_SIZE)}, got {a.shape} for {path}')
    return (a > 127).astype(np.uint8)


def resize_image(a, size):
    """uint8 (H, W) -> uint8 (size, size), PIL bilinear (anti-aliased when shrinking)."""
    return np.asarray(Image.fromarray(a).resize((size, size), Image.BILINEAR), dtype=np.uint8)


def resize_mask(m, size):
    """{0, 1} uint8 (H, W) -> {0, 1} uint8 (size, size): bilinear on 0/255, then > 127."""
    r = Image.fromarray((m * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR)
    return (np.asarray(r, dtype=np.uint8) > 127).astype(np.uint8)


def augment_pair(img, msk, scale=None, flip=None):
    """Training augmentation on uint8 (224, 224) image and {0, 1} mask.
    scale / flip may be given (tests); otherwise drawn with torch's generator."""
    n = NET_SIZE
    if scale is None:
        scale = SCALE_MIN + (SCALE_MAX - SCALE_MIN) * torch.rand(1).item()
    s = int(round(n * scale))
    if s != n:
        img = resize_image(img, s)
        msk = resize_mask(msk, s)
    if s > n:
        oy = int(torch.randint(0, s - n + 1, (1,)).item())
        ox = int(torch.randint(0, s - n + 1, (1,)).item())
        img = img[oy:oy + n, ox:ox + n]
        msk = msk[oy:oy + n, ox:ox + n]
    elif s < n:
        oy = int(torch.randint(0, n - s + 1, (1,)).item())
        ox = int(torch.randint(0, n - s + 1, (1,)).item())
        ci = np.zeros((n, n), np.uint8)
        cm = np.zeros((n, n), np.uint8)
        ci[oy:oy + s, ox:ox + s] = img
        cm[oy:oy + s, ox:ox + s] = msk
        img, msk = ci, cm
    if flip is None:
        flip = torch.rand(1).item() < HFLIP_P
    if flip:
        img = img[:, ::-1]
        msk = msk[:, ::-1]
    return np.ascontiguousarray(img), np.ascontiguousarray(msk)


class CachedSeg(Dataset):
    """One item = one (slice, sequence) image from a 224 cache (TDF-002 format).

    Returns (x[1,224,224] float32, y[1,224,224] float32 {0,1}, index).
    For val/test the original 369 masks come from self.mask369(items).
    stats_path: norm_stats.json with the TRAINING mean/std (default: <cache_dir>/norm_stats.json).
    """

    def __init__(self, cache_dir, split, augment=False, subset=0, seed=42, test_key='',
                 stats_path=None):
        assert_split_open(split, test_key)
        self.split = split
        self.p_img = os.path.join(cache_dir, f'{split}_img224.npy')
        self.p_msk = os.path.join(cache_dir, f'{split}_msk224.npy')
        p369 = os.path.join(cache_dir, f'{split}_msk369.npy')
        self.p_369 = p369 if os.path.isfile(p369) else None
        meta = pd.read_csv(os.path.join(cache_dir, f'{split}_meta.csv'))
        n_img = np.load(self.p_img, mmap_mode='r').shape[0]
        n_msk = np.load(self.p_msk, mmap_mode='r').shape[0]
        if len(meta) != n_img or len(meta) != n_msk:
            raise RuntimeError(f'cache size mismatch for {split}')
        self.rows = np.arange(len(meta))
        if subset:
            rng = np.random.default_rng(seed)
            self.rows = np.sort(rng.choice(len(meta), size=subset, replace=False))
        self.df = meta.iloc[self.rows].reset_index(drop=True)
        stats = load_json(stats_path or os.path.join(cache_dir, 'norm_stats.json'))
        self.mean = float(stats['mean'])
        self.std = float(stats['std'])
        self.augment = augment
        self._img = self._msk = self._m369 = None    # opened lazily in each process

    def __getstate__(self):
        # Windows DataLoader workers receive the dataset by pickling: never pickle the
        # memory-mapped arrays (that would copy ~1 GB into every worker); reopen them instead.
        d = self.__dict__.copy()
        d['_img'] = d['_msk'] = d['_m369'] = None
        return d

    def _open(self):
        if self._img is None:
            self._img = np.load(self.p_img, mmap_mode='r')
            self._msk = np.load(self.p_msk, mmap_mode='r')
            if self.p_369 is not None:
                self._m369 = np.load(self.p_369, mmap_mode='r')

    def __len__(self):
        return len(self.rows)

    def mask369(self, items):
        """Original-size {0,1} masks for dataset items (array of item indices)."""
        self._open()
        if self._m369 is None:
            raise RuntimeError(f'no 369 masks cached for split {self.split}')
        return np.asarray(self._m369[self.rows[np.asarray(items)]])

    def __getitem__(self, i):
        self._open()
        r = self.rows[i]
        img = np.array(self._img[r])
        msk = np.array(self._msk[r])
        if self.augment:
            img, msk = augment_pair(img, msk)
        x = (img.astype(np.float32) / 255.0 - self.mean) / self.std
        y = msk.astype(np.float32)
        return torch.from_numpy(x)[None], torch.from_numpy(y)[None], i
```

### 8.4 `s4lib\models\__init__.py`

```python
"""Model registry for TDF-004.

build_model(name, init, weights_dir) returns (model, report):
  name : 'unet' | 'unext' | 'deeplabv3' | 'swin_unet'
  init : 'scratch'  -> the model's own random initialisation (after set_seed(42) in train.py)
         'imagenet' -> deeplabv3 / swin_unet only: the ImageNet file is loaded (s4lib.pretrained)
Every model takes x[B, 1, 224, 224] (normalised grey image) and returns logits[B, 1, 224, 224].
"""
from .. import pretrained as P
from .deeplab import build_deeplabv3, make_resnet50_dilated
from .swin_unet import build_swin_unet
from .unet import build_unet
from .unext import build_unext

MODELS = ('unet', 'unext', 'deeplabv3', 'swin_unet')
PRETRAINABLE = ('deeplabv3', 'swin_unet')

# Trainable parameters (checked by the unit tests and written to config.json)
EXPECTED_PARAMS = {'unet': 4_317_825, 'unext': 253_417, 'deeplabv3': 39_633_729, 'swin_unet': 27_168_132}


def build_model(name, init='scratch', weights_dir=P.WEIGHTS_DIR):
    if name not in MODELS:
        raise ValueError(f'unknown model {name!r}')
    if init not in ('scratch', 'imagenet'):
        raise ValueError(f'unknown init {init!r}')
    if init == 'imagenet' and name not in PRETRAINABLE:
        raise ValueError(f'{name} has no ImageNet initialisation in TDF-004')
    report = dict(model=name, init=init)
    if name == 'unet':
        return build_unet(), report
    if name == 'unext':
        return build_unext(), report
    if name == 'deeplabv3':
        resnet = make_resnet50_dilated()
        if init == 'imagenet':
            report.update(P.load_resnet50_imagenet(resnet, P.weight_path(P.RESNET_FILE, weights_dir)))
        return build_deeplabv3(resnet), report
    model = build_swin_unet()
    if init == 'imagenet':
        report.update(P.load_swin_imagenet(model.swin_unet, P.weight_path(P.SWIN_FILE, weights_dir)))
    return model, report


def expected_report(name, init):
    if init != 'imagenet':
        return {}
    return P.EXPECTED_RESNET if name == 'deeplabv3' else P.EXPECTED_SWIN


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
```

### 8.5 `s4lib\models\unet.py`

```python
"""U-Net exactly as in TDF-002 (the authors' repository, Segmentation task/unet/src/unet.py).

  in_channels = 1, num_classes = 1 (one logit), base_c = 32, bilinear = True
  4,317,825 parameters. Used by U1 (new recipe) and to evaluate E0 (TDF-002 R2 best.pt):
  the module and parameter names are identical to TDF-002, so E0's checkpoint loads directly.

Shapes for a 224 x 224 input (batch B):
  in_conv  -> B x  32 x 224 x 224
  down1    -> B x  64 x 112 x 112
  down2    -> B x 128 x  56 x  56
  down3    -> B x 256 x  28 x  28
  down4    -> B x 256 x  14 x  14   (512 // 2 because bilinear)
  up1      -> B x 128 x  28 x  28   (+ skip from down3)
  up2      -> B x  64 x  56 x  56   (+ skip from down2)
  up3      -> B x  32 x 112 x 112   (+ skip from down1)
  up4      -> B x  32 x 224 x 224   (+ skip from in_conv)
  out_conv -> B x   1 x 224 x 224   (logits)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, mid_channels=None):
        if mid_channels is None:
            mid_channels = out_channels
        super().__init__(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class Down(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(nn.MaxPool2d(2, stride=2), DoubleConv(in_channels, out_channels))


class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diff_y = x2.size(2) - x1.size(2)
        diff_x = x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])
        return self.conv(torch.cat([x2, x1], dim=1))


class OutConv(nn.Sequential):
    def __init__(self, in_channels, num_classes):
        super().__init__(nn.Conv2d(in_channels, num_classes, kernel_size=1))


class UNet(nn.Module):
    def __init__(self, in_channels=1, num_classes=1, bilinear=True, base_c=32):
        super().__init__()
        self.in_conv = DoubleConv(in_channels, base_c)
        self.down1 = Down(base_c, base_c * 2)
        self.down2 = Down(base_c * 2, base_c * 4)
        self.down3 = Down(base_c * 4, base_c * 8)
        factor = 2 if bilinear else 1
        self.down4 = Down(base_c * 8, base_c * 16 // factor)
        self.up1 = Up(base_c * 16, base_c * 8 // factor, bilinear)
        self.up2 = Up(base_c * 8, base_c * 4 // factor, bilinear)
        self.up3 = Up(base_c * 4, base_c * 2 // factor, bilinear)
        self.up4 = Up(base_c * 2, base_c, bilinear)
        self.out_conv = OutConv(base_c, num_classes)

    def forward(self, x):
        x1 = self.in_conv(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.out_conv(x)


def build_unet():
    return UNet(in_channels=1, num_classes=1, bilinear=True, base_c=32)
```

### 8.6 `s4lib\models\unext.py`

```python
"""UNeXt as the BreastDM authors trained it, re-written in plain PyTorch (no timm, no mmcv).

Source: github.com/smallboy-code/Breast-cancer-dataset, 'Segmentation task/UNeXt-pytorch-main/
archs.py', class UNext. The authors edited the official UNeXt (Valanarasu & Patel, MICCAI 2022)
down to the small configuration (identical to the official UNext_S): conv channels 8/16/32,
token dims 64/128, one shifted-MLP block per stage, drop_path 0 (all DropPath = Identity).
Layer names, operations and initialisation follow that file line by line. The ONLY changes:
  * encoder1 takes in_channels = 1 (the authors hard-coded 3; our input is one grey image)
  * the unused attributes (soft = Softmax, num_heads, qkv_bias, sr_ratios) are left out:
    they have no parameters and are never called.

Shapes for a 224 x 224 input (batch B):
  encoder1+BN, maxpool 2, ReLU  -> t1: B x   8 x 112 x 112
  encoder2+BN, maxpool 2, ReLU  -> t2: B x  16 x  56 x  56
  encoder3+BN, maxpool 2, ReLU  -> t3: B x  32 x  28 x  28
  patch_embed3 (3x3 conv s2) + shifted-MLP block1 + norm3 -> t4: B x 64 x 14 x 14
  patch_embed4 (3x3 conv s2) + shifted-MLP block2 + norm4 -> B x 128 x 7 x 7   (bottleneck)
  decoder1+BN, x2 up, ReLU, + t4 -> B x 64 x 14 x 14 -> dblock1 + dnorm3
  decoder2+BN, x2 up, ReLU, + t3 -> B x 32 x 28 x 28 -> dblock2 + dnorm4
  decoder3+BN, x2 up, ReLU, + t2 -> B x 16 x  56 x  56
  decoder4+BN, x2 up, ReLU, + t1 -> B x  8 x 112 x 112
  decoder5,    x2 up, ReLU       -> B x  8 x 224 x 224
  final 1x1 conv                 -> B x  1 x 224 x 224   (logits)
Up-sampling: F.interpolate(scale 2, bilinear, align_corners=False) as in the authors' file.

Shifted MLP (one block, token dim C, mlp_ratio 1):
  y = x + MLP(LayerNorm(x));  MLP: shift along H (5 channel groups rolled by -2..2 rows)
  -> fc1 (C->C) -> depth-wise 3x3 conv -> GELU -> shift along W -> fc2 (C->C)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _init_like_authors(m):
    """The authors' _init_weights (applied inside shiftmlp, shiftedBlock, OverlapPatchEmbed)."""
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)
    elif isinstance(m, nn.Conv2d):
        fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
        fan_out //= m.groups
        m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
        if m.bias is not None:
            m.bias.data.zero_()


class DWConv(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.transpose(1, 2).view(B, C, H, W)
        x = self.dwconv(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class shiftmlp(nn.Module):  # noqa: N801  (authors' class name kept)
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU,
                 drop=0., shift_size=5):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.dim = in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConv(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
        self.shift_size = shift_size
        self.pad = shift_size // 2
        self.apply(_init_like_authors)

    def _shift(self, x, H, W, dim):
        """Split channels into shift_size groups and roll group g by (g - pad) along `dim`."""
        B, N, C = x.shape
        xn = x.transpose(1, 2).view(B, C, H, W).contiguous()
        xn = F.pad(xn, (self.pad, self.pad, self.pad, self.pad), 'constant', 0)
        xs = torch.chunk(xn, self.shift_size, 1)
        x_shift = [torch.roll(x_c, shift, dim) for x_c, shift in zip(xs, range(-self.pad, self.pad + 1))]
        x_cat = torch.cat(x_shift, 1)
        x_cat = torch.narrow(x_cat, 2, self.pad, H)
        x_s = torch.narrow(x_cat, 3, self.pad, W)
        x_s = x_s.reshape(B, C, H * W).contiguous()
        return x_s.transpose(1, 2)

    def forward(self, x, H, W):
        x = self.fc1(self._shift(x, H, W, 2))      # shift along H (rows)
        x = self.dwconv(x, H, W)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(self._shift(x, H, W, 3))      # shift along W (columns)
        x = self.drop(x)
        return x


class shiftedBlock(nn.Module):  # noqa: N801
    def __init__(self, dim, mlp_ratio=1., drop=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.drop_path = nn.Identity()               # drop_path_rate = 0 in the authors' model
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = shiftmlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer,
                            drop=drop)
        self.apply(_init_like_authors)

    def forward(self, x, H, W):
        return x + self.drop_path(self.mlp(self.norm2(x), H, W))


class OverlapPatchEmbed(nn.Module):
    def __init__(self, patch_size=3, stride=2, in_chans=3, embed_dim=768):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=stride,
                              padding=(patch_size // 2, patch_size // 2))
        self.norm = nn.LayerNorm(embed_dim)
        self.apply(_init_like_authors)

    def forward(self, x):
        x = self.proj(x)
        _, _, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, H, W


class UNext(nn.Module):
    """The authors' UNext (small configuration). embed_dims = [32, 64, 128]."""

    def __init__(self, num_classes=1, in_channels=1, embed_dims=(32, 64, 128),
                 norm_layer=nn.LayerNorm):
        super().__init__()
        self.encoder1 = nn.Conv2d(in_channels, 8, 3, stride=1, padding=1)
        self.encoder2 = nn.Conv2d(8, 16, 3, stride=1, padding=1)
        self.encoder3 = nn.Conv2d(16, 32, 3, stride=1, padding=1)
        self.ebn1 = nn.BatchNorm2d(8)
        self.ebn2 = nn.BatchNorm2d(16)
        self.ebn3 = nn.BatchNorm2d(32)
        self.norm3 = norm_layer(embed_dims[1])
        self.norm4 = norm_layer(embed_dims[2])
        self.dnorm3 = norm_layer(64)
        self.dnorm4 = norm_layer(32)
        self.block1 = nn.ModuleList([shiftedBlock(dim=embed_dims[1], mlp_ratio=1, norm_layer=norm_layer)])
        self.block2 = nn.ModuleList([shiftedBlock(dim=embed_dims[2], mlp_ratio=1, norm_layer=norm_layer)])
        self.dblock1 = nn.ModuleList([shiftedBlock(dim=embed_dims[1], mlp_ratio=1, norm_layer=norm_layer)])
        self.dblock2 = nn.ModuleList([shiftedBlock(dim=embed_dims[0], mlp_ratio=1, norm_layer=norm_layer)])
        self.patch_embed3 = OverlapPatchEmbed(patch_size=3, stride=2, in_chans=embed_dims[0],
                                              embed_dim=embed_dims[1])
        self.patch_embed4 = OverlapPatchEmbed(patch_size=3, stride=2, in_chans=embed_dims[1],
                                              embed_dim=embed_dims[2])
        self.decoder1 = nn.Conv2d(128, 64, 3, stride=1, padding=1)
        self.decoder2 = nn.Conv2d(64, 32, 3, stride=1, padding=1)
        self.decoder3 = nn.Conv2d(32, 16, 3, stride=1, padding=1)
        self.decoder4 = nn.Conv2d(16, 8, 3, stride=1, padding=1)
        self.decoder5 = nn.Conv2d(8, 8, 3, stride=1, padding=1)
        self.dbn1 = nn.BatchNorm2d(64)
        self.dbn2 = nn.BatchNorm2d(32)
        self.dbn3 = nn.BatchNorm2d(16)
        self.dbn4 = nn.BatchNorm2d(8)
        self.final = nn.Conv2d(8, num_classes, kernel_size=1)

    @staticmethod
    def _up(x):
        return F.interpolate(x, scale_factor=(2, 2), mode='bilinear')

    def forward(self, x):
        B = x.shape[0]
        # ---- encoder: conv stages
        out = F.relu(F.max_pool2d(self.ebn1(self.encoder1(x)), 2, 2))
        t1 = out
        out = F.relu(F.max_pool2d(self.ebn2(self.encoder2(out)), 2, 2))
        t2 = out
        out = F.relu(F.max_pool2d(self.ebn3(self.encoder3(out)), 2, 2))
        t3 = out
        # ---- tokenized MLP stage
        out, H, W = self.patch_embed3(out)
        for blk in self.block1:
            out = blk(out, H, W)
        out = self.norm3(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        t4 = out
        # ---- bottleneck
        out, H, W = self.patch_embed4(out)
        for blk in self.block2:
            out = blk(out, H, W)
        out = self.norm4(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        # ---- decoder
        out = F.relu(self._up(self.dbn1(self.decoder1(out))))
        out = torch.add(out, t4)
        _, _, H, W = out.shape
        out = out.flatten(2).transpose(1, 2)
        for blk in self.dblock1:
            out = blk(out, H, W)
        out = self.dnorm3(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        out = F.relu(self._up(self.dbn2(self.decoder2(out))))
        out = torch.add(out, t3)
        _, _, H, W = out.shape
        out = out.flatten(2).transpose(1, 2)
        for blk in self.dblock2:
            out = blk(out, H, W)
        out = self.dnorm4(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        out = F.relu(self._up(self.dbn3(self.decoder3(out))))
        out = torch.add(out, t2)
        out = F.relu(self._up(self.dbn4(self.decoder4(out))))
        out = torch.add(out, t1)
        out = F.relu(self._up(self.decoder5(out)))
        return self.final(out)


def build_unext():
    return UNext(num_classes=1, in_channels=1)
```

### 8.7 `s4lib\models\deeplab.py`

```python
"""DeepLabV3 with a dilated ResNet-50 backbone (torchvision), one output logit.

Construction (identical for T3 'imagenet' and T4 'scratch'; only the starting weights differ):
  resnet = torchvision.models.resnet50(weights=None, replace_stride_with_dilation=[False, True, True])
      -> output stride 8 (layer3 dilation 2, layer4 dilation 4), as torchvision's deeplabv3_resnet50
  [T3 only] the ImageNet IMAGENET1K_V1 weights (weights/resnet50-0676ba61.pth) are loaded into
      `resnet` with strict=True BEFORE the head is attached (s4lib.pretrained)
  backbone = IntermediateLayerGetter(resnet, {'layer4': 'out'})      (conv1 ... layer4; no avgpool/fc)
  model    = DeepLabV3(backbone, DeepLabHead(2048, 1), aux_classifier=None)
This is exactly torchvision's deeplabv3_resnet50(num_classes=1, aux_loss=False): 39,633,729 parameters.

Input: our 1-channel normalised image is repeated to 3 channels (x.repeat(1, 3, 1, 1)), so the
ImageNet stem conv (3 input channels) is used unchanged; the scratch model is built the same way.

Shapes for a 224 x 224 input (batch B):
  x.repeat           -> B x    3 x 224 x 224
  conv1 s2 + maxpool -> B x   64 x  56 x  56
  layer1             -> B x  256 x  56 x  56
  layer2 (s2)        -> B x  512 x  28 x  28
  layer3 (dil 2)     -> B x 1024 x  28 x  28
  layer4 (dil 4)     -> B x 2048 x  28 x  28
  ASPP (1x1, 3x3 dil 12/24/36, image pooling) + 1x1 proj + dropout 0.5 -> B x 256 x 28 x 28
  3x3 conv + BN + ReLU + 1x1 conv  -> B x 1 x 28 x 28
  bilinear up-sampling x8 (align_corners=False, inside torchvision) -> B x 1 x 224 x 224 (logits)
"""
import torch.nn as nn
import torchvision
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.models.segmentation.deeplabv3 import DeepLabHead, DeepLabV3


def make_resnet50_dilated():
    return torchvision.models.resnet50(weights=None, replace_stride_with_dilation=[False, True, True])


class DeepLabV3R50(nn.Module):
    def __init__(self, resnet=None):
        super().__init__()
        resnet = resnet if resnet is not None else make_resnet50_dilated()
        backbone = IntermediateLayerGetter(resnet, return_layers={'layer4': 'out'})
        self.net = DeepLabV3(backbone, DeepLabHead(2048, 1), None)

    def forward(self, x):
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)
        return self.net(x)['out']


def build_deeplabv3(resnet=None):
    return DeepLabV3R50(resnet)
```

### 8.8 `s4lib\models\swin_unet.py`

```python
"""Swin-Unet (Cao et al., ECCV Workshops 2022/2023) re-written in plain PyTorch (no timm, no einops).

Source: github.com/HuCaoFighting/Swin-Unet, networks/swin_transformer_unet_skip_expand_decoder_sys.py
(class SwinTransformerSys) and networks/vision_transformer.py (class SwinUnet), with the official
config configs/swin_tiny_patch4_window7_224_lite.yaml:
  img 224, patch 4, in_chans 3, embed_dim 96, depths [2, 2, 2, 2], num_heads [3, 6, 12, 24],
  window 7, mlp_ratio 4, qkv_bias True, qk_scale None, drop 0, attn_drop 0, drop_path 0.2,
  ape False, patch_norm True, final_upsample 'expand_first'.
Module and parameter names are kept identical to the official code so that the official
ImageNet loading rule (s4lib.pretrained.load_swin_imagenet) maps the Swin-T weights 1:1.
Changes (no numerical effect): timm DropPath / trunc_normal_ / to_2tuple and einops.rearrange
are replaced by the equivalent plain-PyTorch code below; torch.meshgrid gets indexing='ij'
(the old default); the unused MoE / flops / print code is left out; num_classes = 1.

The wrapper SwinUnet repeats a 1-channel input to 3 channels, exactly as the official SwinUnet.

Shapes for a 224 x 224 input (batch B; tokens are B x L x C, L = H*W):
  repeat to 3 channels                         B x 3 x 224 x 224
  patch_embed: 4x4 conv s4 + LayerNorm         B x 3136 x 96    (56 x 56 tokens)     -> skip s0
  layers.0: 2 Swin blocks (W-MSA, SW-MSA), 3 heads, then PatchMerging  -> B x 784 x 192 (28x28)  -> skip s1
  layers.1: 2 blocks, 6 heads,  PatchMerging   B x 196 x 384    (14 x 14)                         -> skip s2
  layers.2: 2 blocks, 12 heads, PatchMerging   B x  49 x 768    (7 x 7)
  layers.3: 2 blocks, 24 heads (window = 7 = whole map, no shift); norm   B x 49 x 768  (bottleneck)
  layers_up.0: PatchExpand x2                  B x 196 x 384    (14 x 14)
  concat s2 (768) -> Linear 768->384 -> layers_up.1: 2 blocks, PatchExpand  -> B x 784 x 192  (28 x 28)
  concat s1 (384) -> Linear 384->192 -> layers_up.2: 2 blocks, PatchExpand  -> B x 3136 x 96  (56 x 56)
  concat s0 (192) -> Linear 192->96  -> layers_up.3: 2 blocks (no expand); norm_up -> B x 3136 x 96
  up: FinalPatchExpand_X4 (Linear 96->1536, rearrange 4x4, LayerNorm) -> B x 50176 x 96 -> B x 96 x 224 x 224
  output: 1x1 conv (no bias)                   B x 1 x 224 x 224  (logits)
Note: as in the official code, skip s0 is the patch-embedding output and s1/s2 are the INPUTS of
layers.1/layers.2 (x_downsample holds each layer's input).

Swin block (dim C, heads h, window 7, shift 0 or 3):
  x = x + DropPath(W-MSA(LN(x)))   with cyclic shift by -3 before and +3 after for odd blocks,
                                    attention inside 7x7 windows + learned relative position bias,
                                    mask -100 between regions that were not neighbours before the shift
  x = x + DropPath(MLP(LN(x)))     MLP: Linear C->4C, GELU, Linear 4C->C
"""
import torch
import torch.nn as nn


def drop_path(x, drop_prob=0., training=False):
    """Stochastic depth per sample (same as timm.layers.drop_path, scale_by_keep=True)."""
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


def trunc_normal_(t, std=.02):
    """timm trunc_normal_(t, std): normal(0, std) truncated at the ABSOLUTE bounds [-2, 2]."""
    return nn.init.trunc_normal_(t, mean=0., std=std, a=-2., b=2.)


def rearrange_expand(x, p):
    """einops 'b h w (p1 p2 c) -> b (h p1) (w p2) c' with p1 = p2 = p."""
    B, H, W, C = x.shape
    c = C // (p * p)
    x = x.view(B, H, W, p, p, c).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(B, H * p, W * p, c)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def window_partition(x, window_size):
    """(B, H, W, C) -> (num_windows*B, window_size, window_size, C)"""
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)


def window_reverse(windows, window_size, H, W):
    """(num_windows*B, window_size, window_size, C) -> (B, H, W, C)"""
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)


class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # (Wh, Ww)
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing='ij'))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer('relative_position_index', relative_position_index)
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))
        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        attn = self.softmax(attn)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwinTransformerBlock(nn.Module):
    def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        assert 0 <= self.shift_size < self.window_size, 'shift_size must in 0-window_size'
        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(dim, window_size=(self.window_size, self.window_size),
                                    num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
                                    attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        if self.shift_size > 0:
            H, W = self.input_resolution
            img_mask = torch.zeros((1, H, W, 1))
            h_slices = (slice(0, -self.window_size), slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))
            w_slices = (slice(0, -self.window_size), slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1
            mask_windows = window_partition(img_mask, self.window_size)
            mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        else:
            attn_mask = None
        self.register_buffer('attn_mask', attn_mask)

    def forward(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, 'input feature has wrong size'
        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x
        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)
        attn_windows = self.attn(x_windows, mask=self.attn_mask)
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
        x = x.view(B, H * W, C)
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchMerging(nn.Module):
    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, 'input feature has wrong size'
        x = x.view(B, H, W, C)
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], -1)
        x = x.view(B, -1, 4 * C)
        x = self.norm(x)
        x = self.reduction(x)
        return x


class PatchExpand(nn.Module):
    def __init__(self, input_resolution, dim, dim_scale=2, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.expand = nn.Linear(dim, 2 * dim, bias=False) if dim_scale == 2 else nn.Identity()
        self.norm = norm_layer(dim // dim_scale)

    def forward(self, x):
        H, W = self.input_resolution
        x = self.expand(x)
        B, L, C = x.shape
        assert L == H * W, 'input feature has wrong size'
        x = x.view(B, H, W, C)
        x = rearrange_expand(x, 2)
        x = x.reshape(B, -1, C // 4)
        x = self.norm(x)
        return x


class FinalPatchExpand_X4(nn.Module):  # noqa: N801  (official class name kept)
    def __init__(self, input_resolution, dim, dim_scale=4, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.dim_scale = dim_scale
        self.expand = nn.Linear(dim, 16 * dim, bias=False)
        self.output_dim = dim
        self.norm = norm_layer(self.output_dim)

    def forward(self, x):
        H, W = self.input_resolution
        x = self.expand(x)
        B, L, C = x.shape
        assert L == H * W, 'input feature has wrong size'
        x = x.view(B, H, W, C)
        x = rearrange_expand(x, self.dim_scale)
        x = x.reshape(B, -1, self.output_dim)
        x = self.norm(x)
        return x


class BasicLayer(nn.Module):
    def __init__(self, dim, input_resolution, depth, num_heads, window_size, mlp_ratio=4., qkv_bias=True,
                 qk_scale=None, drop=0., attn_drop=0., drop_path=0., norm_layer=nn.LayerNorm, downsample=None):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(dim=dim, input_resolution=input_resolution, num_heads=num_heads,
                                 window_size=window_size, shift_size=0 if (i % 2 == 0) else window_size // 2,
                                 mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale, drop=drop,
                                 attn_drop=attn_drop,
                                 drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                                 norm_layer=norm_layer)
            for i in range(depth)])
        self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer) if downsample else None

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class BasicLayer_up(nn.Module):  # noqa: N801
    def __init__(self, dim, input_resolution, depth, num_heads, window_size, mlp_ratio=4., qkv_bias=True,
                 qk_scale=None, drop=0., attn_drop=0., drop_path=0., norm_layer=nn.LayerNorm, upsample=None):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(dim=dim, input_resolution=input_resolution, num_heads=num_heads,
                                 window_size=window_size, shift_size=0 if (i % 2 == 0) else window_size // 2,
                                 mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale, drop=drop,
                                 attn_drop=attn_drop,
                                 drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                                 norm_layer=norm_layer)
            for i in range(depth)])
        self.upsample = (PatchExpand(input_resolution, dim=dim, dim_scale=2, norm_layer=norm_layer)
                         if upsample is not None else None)

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        if self.upsample is not None:
            x = self.upsample(x)
        return x


class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        patches_resolution = [img_size // patch_size, img_size // patch_size]
        self.img_size = (img_size, img_size)
        self.patch_size = (patch_size, patch_size)
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = norm_layer(embed_dim) if norm_layer is not None else None

    def forward(self, x):
        B, C, H, W = x.shape
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj(x).flatten(2).transpose(1, 2)
        if self.norm is not None:
            x = self.norm(x)
        return x


class SwinTransformerSys(nn.Module):
    def __init__(self, img_size=224, patch_size=4, in_chans=3, num_classes=1, embed_dim=96,
                 depths=(2, 2, 2, 2), num_heads=(3, 6, 12, 24), window_size=7, mlp_ratio=4.,
                 qkv_bias=True, qk_scale=None, drop_rate=0., attn_drop_rate=0., drop_path_rate=0.2,
                 norm_layer=nn.LayerNorm, patch_norm=True):
        super().__init__()
        depths = list(depths)
        num_heads = list(num_heads)
        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.patch_norm = patch_norm
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        self.mlp_ratio = mlp_ratio
        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, in_chans=in_chans,
                                      embed_dim=embed_dim, norm_layer=norm_layer if self.patch_norm else None)
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution
        self.pos_drop = nn.Dropout(p=drop_rate)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        # encoder and bottleneck
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            self.layers.append(BasicLayer(
                dim=int(embed_dim * 2 ** i_layer),
                input_resolution=(patches_resolution[0] // (2 ** i_layer), patches_resolution[1] // (2 ** i_layer)),
                depth=depths[i_layer], num_heads=num_heads[i_layer], window_size=window_size,
                mlp_ratio=self.mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale, drop=drop_rate,
                attn_drop=attn_drop_rate, drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer, downsample=PatchMerging if (i_layer < self.num_layers - 1) else None))
        # decoder
        self.layers_up = nn.ModuleList()
        self.concat_back_dim = nn.ModuleList()
        for i_layer in range(self.num_layers):
            j = self.num_layers - 1 - i_layer
            dim_j = int(embed_dim * 2 ** j)
            res_j = (patches_resolution[0] // (2 ** j), patches_resolution[1] // (2 ** j))
            concat_linear = nn.Linear(2 * dim_j, dim_j) if i_layer > 0 else nn.Identity()
            if i_layer == 0:
                layer_up = PatchExpand(input_resolution=res_j, dim=dim_j, dim_scale=2, norm_layer=norm_layer)
            else:
                layer_up = BasicLayer_up(
                    dim=dim_j, input_resolution=res_j, depth=depths[j], num_heads=num_heads[j],
                    window_size=window_size, mlp_ratio=self.mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                    drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[sum(depths[:j]):sum(depths[:j + 1])],
                    norm_layer=norm_layer, upsample=PatchExpand if (i_layer < self.num_layers - 1) else None)
            self.layers_up.append(layer_up)
            self.concat_back_dim.append(concat_linear)
        self.norm = norm_layer(self.num_features)
        self.norm_up = norm_layer(self.embed_dim)
        self.up = FinalPatchExpand_X4(input_resolution=(img_size // patch_size, img_size // patch_size),
                                      dim_scale=4, dim=embed_dim)
        self.output = nn.Conv2d(in_channels=embed_dim, out_channels=self.num_classes, kernel_size=1, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x):
        x = self.patch_embed(x)
        x = self.pos_drop(x)
        x_downsample = []
        for layer in self.layers:
            x_downsample.append(x)
            x = layer(x)
        x = self.norm(x)
        return x, x_downsample

    def forward_up_features(self, x, x_downsample):
        for inx, layer_up in enumerate(self.layers_up):
            if inx == 0:
                x = layer_up(x)
            else:
                x = torch.cat([x, x_downsample[3 - inx]], -1)
                x = self.concat_back_dim[inx](x)
                x = layer_up(x)
        x = self.norm_up(x)
        return x

    def up_x4(self, x):
        H, W = self.patches_resolution
        B, L, C = x.shape
        assert L == H * W, 'input features has wrong size'
        x = self.up(x)
        x = x.view(B, 4 * H, 4 * W, -1)
        x = x.permute(0, 3, 1, 2)
        x = self.output(x)
        return x

    def forward(self, x):
        x, x_downsample = self.forward_features(x)
        x = self.forward_up_features(x, x_downsample)
        return self.up_x4(x)


class SwinUnet(nn.Module):
    """Official wrapper: 1-channel input is repeated to 3 channels."""

    def __init__(self):
        super().__init__()
        self.swin_unet = SwinTransformerSys(
            img_size=224, patch_size=4, in_chans=3, num_classes=1, embed_dim=96, depths=(2, 2, 2, 2),
            num_heads=(3, 6, 12, 24), window_size=7, mlp_ratio=4., qkv_bias=True, qk_scale=None,
            drop_rate=0., attn_drop_rate=0., drop_path_rate=0.2, patch_norm=True)

    def forward(self, x):
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)
        return self.swin_unet(x)


def build_swin_unet():
    return SwinUnet()
```

### 8.9 `s4lib\pretrained.py`

```python
"""ImageNet weights for TDF-004: the two allowed files, their checks, and how they are loaded.

Only these two files may be downloaded (approved by the user on 8 Dec 2026). fetch_weights.py
downloads them into weights\\ and checks them; training refuses to start if a check fails.
Both files are read with torch.load(..., weights_only=True): tensors only, no code is executed.

  Swin-T, ImageNet-1K (Microsoft, official Swin Transformer release v1.0.0)
    weights/swin_tiny_patch4_window7_224.pth, 114,342,173 bytes, full SHA-256 below
    (checked by Claude on 8 Dec 2026). Content: {'model': 190 tensors}.
  ResNet-50, ImageNet-1K, torchvision IMAGENET1K_V1
    weights/resnet50-0676ba61.pth, 102,530,333 bytes, full SHA-256 below (recorded by Codex on the
    user's PC on 8 Dec 2026; it starts with 0676ba61 as torchvision's file-name rule requires).
    Amendment TDF-004-A1: this is an old-format state_dict of 267 tensors: it has NO BatchNorm
    'num_batches_tracked' counters (53 of them; a fresh resnet50().state_dict() has 320 entries).
    PyTorch's BatchNorm loader accepts such files under strict=True and keeps the model's own counter
    (0 for a new model); this is exactly how torchvision itself loads this file. The counters only
    matter when BatchNorm momentum is None; torchvision uses momentum 0.1, so nothing changes.

Loading rules
  ResNet-50 (T3): the checkpoint is loaded into the dilated torchvision resnet50 with strict=True
    (dilation changes no weight shape), then the DeepLabV3 head is attached. The fc layer is
    dropped by IntermediateLayerGetter (not used): 265 of the 267 tensors reach the backbone.
  Swin-T (T2): the official Swin-Unet rule (networks/vision_transformer.py, SwinUnet.load_from):
    every checkpoint key 'layers.<i>.<rest>' is also copied to 'layers_up.<3-i>.<rest>' (decoder
    initialised by mirroring the encoder); then every key that exists in the model with the same
    shape is loaded (strict=False). Keys absent from the model (head, layers.2.blocks.2-5,
    downsample keys mapped to the decoder, layers.3 mapped to layers_up.0) are ignored, exactly as
    in the official code. Expected counts are fixed below; training STOPs if they differ.
"""
import os

import torch

from .common import WEIGHTS_DIR

SWIN_FILE = 'swin_tiny_patch4_window7_224.pth'
SWIN_URL = 'https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_tiny_patch4_window7_224.pth'
SWIN_SHA256 = '9f71c168d837d1b99dd1dc29e14990a7a9e8bdc5f673d46b04fe36fe15590ad3'
SWIN_BYTES = 114342173

RESNET_FILE = 'resnet50-0676ba61.pth'
RESNET_URL = 'https://download.pytorch.org/models/resnet50-0676ba61.pth'
RESNET_SHA256 = '0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a'
RESNET_BYTES = 102530333

# Expected loading counts (computed by Claude with the real Swin-T file and torchvision 0.24.1)
EXPECTED_SWIN = dict(n_checkpoint=190, n_loaded=217, n_loaded_encoder=130, n_loaded_decoder=87,
                     n_shape_mismatch=0, n_model_keys_not_loaded=21)
# The 21 keys left at their random initialisation are decoder-only layers with no encoder
# counterpart: layers_up.0 / layers_up.1-2 .upsample (PatchExpand), concat_back_dim.1-3,
# norm_up, up (FinalPatchExpand_X4) and output (1x1 conv).
# A1: 267 file tensors = 265 backbone tensors + fc.weight + fc.bias; 53 BatchNorm counters are not
# in the file and keep the model's own value (0).
EXPECTED_RESNET = dict(n_checkpoint=267, n_loaded=265, n_bn_counters_not_in_file=53)


def weight_path(name, weights_dir=WEIGHTS_DIR):
    return os.path.join(weights_dir, name)


def load_checkpoint(path):
    """Tensors only (weights_only=True): no code from the file is executed."""
    return torch.load(path, map_location='cpu', weights_only=True)


def load_resnet50_imagenet(resnet, path):
    """Load the torchvision ImageNet ResNet-50 file into `resnet` (strict). Returns a report dict."""
    sd = load_checkpoint(path)
    n_checkpoint = len(sd)                                    # counted before loading
    n_fc = sum(1 for k in sd if k.startswith('fc.'))
    model_keys = resnet.state_dict().keys()
    counters = [k for k in model_keys if k.endswith('num_batches_tracked')]
    n_counters_missing = sum(1 for k in counters if k not in sd)
    resnet.load_state_dict(sd, strict=True)
    other_missing = [k for k in model_keys if k not in sd and not k.endswith('num_batches_tracked')]
    if other_missing:
        raise RuntimeError(f'ResNet-50 file lacks model keys: {other_missing[:5]}')
    return dict(file=os.path.basename(path), n_checkpoint=n_checkpoint, n_loaded=n_checkpoint - n_fc,
                n_bn_counters_not_in_file=n_counters_missing,
                note='strict=True into resnet50; BatchNorm counters absent from the file keep the '
                     "model's value; fc.* dropped afterwards by IntermediateLayerGetter")


def load_swin_imagenet(swin_sys, path):
    """Official Swin-Unet loading rule into SwinTransformerSys `swin_sys`. Returns a report dict."""
    ckpt = load_checkpoint(path)
    if 'model' not in ckpt:
        raise RuntimeError(f'{path}: expected a dict with key "model" (official Swin-T release)')
    pre = ckpt['model']
    model_dict = swin_sys.state_dict()
    full = dict(pre)
    for k, v in pre.items():
        if k.startswith('layers.'):
            full['layers_up.' + str(3 - int(k[7:8])) + k[8:]] = v
    loaded, mismatch = {}, []
    for k, v in full.items():
        if k in model_dict:
            if tuple(v.shape) == tuple(model_dict[k].shape):
                loaded[k] = v
            else:
                mismatch.append(k)
    missing, unexpected = swin_sys.load_state_dict(loaded, strict=False)
    if unexpected:
        raise RuntimeError(f'unexpected keys while loading Swin-T: {unexpected[:5]}')
    return dict(file=os.path.basename(path), n_checkpoint=len(pre), n_loaded=len(loaded),
                n_loaded_encoder=sum(1 for k in loaded if not k.startswith('layers_up.')),
                n_loaded_decoder=sum(1 for k in loaded if k.startswith('layers_up.')),
                n_shape_mismatch=len(mismatch), shape_mismatch=mismatch,
                n_model_keys_not_loaded=len(missing), model_keys_not_loaded=list(missing))


def check_report(report, expected):
    """List of differences between a loading report and the expected counts (empty = OK)."""
    return [f'{k}: got {report.get(k)}, expected {v}' for k, v in expected.items() if report.get(k) != v]
```

### 8.10 `s4lib\losses.py`

```python
"""Loss for TDF-004 (unchanged from TDF-002): L = BCE + DiceLoss, weights 1 : 1.

  BCE      = mean over all pixels of the batch of
             -[g log s(z) + (1 - g) log(1 - s(z))]        (s = sigmoid, z = logit)
  DiceLoss = 1 - mean over images i of
             (2 * sum(p_i * g_i) + 1) / (sum(p_i) + sum(g_i) + 1)    (p = s(z), smooth = 1)

Computed in float32 even when the forward pass ran in float16 (AMP).
Returns (total, bce, dice_loss); the last two are detached, for logging.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEDiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, target):
        logits = logits.float()
        target = target.float()
        bce = F.binary_cross_entropy_with_logits(logits, target)
        p = torch.sigmoid(logits)
        dims = tuple(range(1, logits.dim()))
        inter = (p * target).sum(dims)
        denom = p.sum(dims) + target.sum(dims)
        dice = (2.0 * inter + self.smooth) / (denom + self.smooth)
        dice_loss = 1.0 - dice.mean()
        return bce + dice_loss, bce.detach(), dice_loss.detach()
```

### 8.11 `s4lib\metrics.py`

```python
"""Metrics for TDF-004 (definitions identical to TDF-002).

Prediction: tumour where logit > 0 (= probability > 0.5).

Per image, with TP, FP, FN pixel counts:
  Dice      = 2TP / (2TP + FP + FN)        (1 if 2TP + FP + FN = 0)
  IoU       = TP / (TP + FP + FN)          (1 if TP + FP + FN = 0)
  Precision = TP / (TP + FP)               (if TP + FP = 0: 1 when FN = 0, else 0)
  Recall    = TP / (TP + FN)               (if TP + FN = 0: 1 when FP = 0, else 0)
  (every image in this dataset contains tumour, so an empty prediction scores Dice 0, precision 0)

A. PRIMARY (original resolution): logits up-sampled 224 -> 369 (bilinear, align_corners=False),
   compared with the ORIGINAL 369 mask.
   image-macro   = mean over images
   patient-macro = mean over patients of (mean over that patient's images)   <- selection metric
B. PAPER-STYLE (224, as the authors' code computes Table 2):
   DSC  = mean over images of the per-image tumour Dice at 224
   mIoU = mean of tumour IoU and background IoU from ONE confusion matrix over all pixels
          (tumour IoU = TP/(TP+FP+FN), background IoU = TN/(TN+FN+FP))
   PPV  = TP / (TP + FP) from the same matrix
Both A and B are reported for ALL 17 sequences (the protocol) and for the SUB2 images only.
"""
import numpy as np
import torch

SCORE_COLS = ['dice', 'iou', 'precision', 'recall']


@torch.no_grad()
def confusion_counts(pred, gt):
    """pred, gt: bool tensors B x H x W (or B x 1 x H x W). Returns int64 numpy TP, FP, FN, TN (B,)."""
    dims = tuple(range(1, pred.dim()))
    tp = (pred & gt).sum(dims)
    fp = (pred & ~gt).sum(dims)
    fn = (~pred & gt).sum(dims)
    tn = (~pred & ~gt).sum(dims)
    return [t.long().cpu().numpy() for t in (tp, fp, fn, tn)]


def scores_from_counts(tp, fp, fn):
    tp = np.asarray(tp, dtype=np.float64)
    fp = np.asarray(fp, dtype=np.float64)
    fn = np.asarray(fn, dtype=np.float64)
    d_den = 2 * tp + fp + fn
    i_den = tp + fp + fn
    p_den = tp + fp
    r_den = tp + fn
    with np.errstate(divide='ignore', invalid='ignore'):
        dice = np.where(d_den > 0, 2 * tp / d_den, 1.0)
        iou = np.where(i_den > 0, tp / i_den, 1.0)
        prec = np.where(p_den > 0, tp / p_den, np.where(fn == 0, 1.0, 0.0))
        rec = np.where(r_den > 0, tp / r_den, np.where(fp == 0, 1.0, 0.0))
    return dict(dice=dice, iou=iou, precision=prec, recall=rec)


def summarise(per, suffix=''):
    """per: DataFrame with pid and score columns named <score><suffix>. Image- and patient-macro."""
    out = {}
    for c in SCORE_COLS:
        col = c + suffix
        out[f'{c}_image'] = float(per[col].mean())
        out[f'{c}_patient'] = float(per.groupby('pid')[col].mean().mean())
    out['n_images'] = int(len(per))
    out['n_patients'] = int(per.pid.nunique())
    return out


def paper_style(per):
    """per: DataFrame with per-image 224 counts tp224, fp224, fn224, tn224 and dice224."""
    tp, fp, fn, tn = (float(per[c].sum()) for c in ('tp224', 'fp224', 'fn224', 'tn224'))
    iou_t = tp / (tp + fp + fn) if tp + fp + fn > 0 else 1.0
    iou_b = tn / (tn + fn + fp) if tn + fn + fp > 0 else 1.0
    return dict(dsc=float(per.dice224.mean()), miou=(iou_t + iou_b) / 2.0,
                iou_tumour_pooled=iou_t, iou_background_pooled=iou_b,
                ppv=tp / (tp + fp) if tp + fp > 0 else 0.0)


def full_summary(per):
    """A (369) and B (224) summaries, keys prefixed 'A_' / 'B_'."""
    out = {f'A_{k}': v for k, v in summarise(per, '369').items()}
    out.update({f'B_{k}': v for k, v in paper_style(per).items()})
    return out


def patient_dice(per):
    """Series pid -> mean Dice (369) over that patient's images."""
    return per.groupby('pid').dice369.mean()
```

### 8.12 `s4lib\engine.py`

```python
"""Training recipe, schedule, stopping rules and the train / evaluation loops (TDF-004).

One recipe for every model (frozen, approved by the user on 8 Dec 2026):
  SGD lr 0.01, momentum 0.9, weight decay 1e-4 (all parameters)
  LR = 0.01 x f(step): 1 warm-up epoch (factor 1e-3 -> 1), then poly 0.9 down to 0 at the end of
       epoch 40 (the authors' create_lr_scheduler, as TDF-002 R2), stepped after every batch
  at most 40 epochs, batch 16 (drop_last), BCE + Dice, AMP float16, seed 42
  best.pt = epoch with the highest VALIDATION patient-macro Dice (369, all 17 sequences);
            ties keep the earlier epoch
  late early stopping: never before epoch 30. From epoch 30 on, training stops at the end of the
       first epoch e with  e - best_epoch >= 5  (no new best for 5 consecutive epochs).
  safety stop: at epoch 10, validation patient Dice < 0.05 (the model has not learned at all)
  non-finite training loss -> the run fails (exception)
"""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .common import ORIG_SIZE, SEED
from .metrics import confusion_counts, full_summary, scores_from_counts

RECIPE = dict(optimizer='sgd', lr=0.01, momentum=0.9, weight_decay=1e-4,
              schedule='warmup_poly', warmup_epochs=1, warmup_factor=1e-3, poly_power=0.9)
MAX_EPOCHS = 40
BATCH_SIZE = 16
LATE_STOP_START = 30
LATE_STOP_PATIENCE = 5
SAFETY_EPOCH, SAFETY_DICE = 10, 0.05


def make_optimizer(model, r=RECIPE):
    return torch.optim.SGD(model.parameters(), lr=r['lr'], momentum=r['momentum'],
                           weight_decay=r['weight_decay'])


def warmup_poly_lambda(num_step, epochs, warmup_epochs=1, warmup_factor=1e-3, power=0.9):
    """Copy of the authors' create_lr_scheduler factor (train_utils/train_and_eval.py).
    x = number of scheduler steps taken (one per batch)."""
    def f(x):
        if x <= warmup_epochs * num_step:
            alpha = float(x) / (warmup_epochs * num_step)
            return warmup_factor * (1 - alpha) + alpha
        return max(0.0, 1 - (x - warmup_epochs * num_step)
                   / ((epochs - warmup_epochs) * num_step)) ** power
    return f


def make_scheduler(opt, steps_per_epoch, epochs, r=RECIPE):
    f = warmup_poly_lambda(steps_per_epoch, epochs, r['warmup_epochs'], r['warmup_factor'],
                           r['poly_power'])
    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=f)


def late_stop(epoch, best_epoch, start=LATE_STOP_START, patience=LATE_STOP_PATIENCE):
    """True if training must stop after `epoch` (late early stopping, see module docstring)."""
    return epoch >= start and epoch - best_epoch >= patience


# ----------------------------------------------------------------- loaders and loops
def seed_worker(worker_id):
    import random
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def make_loader(ds, batch_size, shuffle, num_workers, seed=SEED, drop_last=False):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), drop_last=drop_last,
                      worker_init_fn=seed_worker, generator=g,
                      persistent_workers=num_workers > 0)


def train_one_epoch(model, loader, loss_fn, optimizer, scaler, device, amp, scheduler, max_batches=0):
    model.train()
    t0 = time.time()
    tot = bce_s = dice_s = 0.0
    n = 0
    for b, (x, y, _) in enumerate(loader):
        if max_batches and b >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=amp and device.type == 'cuda'):
            logits = model(x)
        loss, bce, dloss = loss_fn(logits, y)
        if not math.isfinite(loss.item()):
            raise RuntimeError(f'STOP: non-finite training loss {loss.item()} at batch {b}')
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        tot += loss.item()
        bce_s += bce.item()
        dice_s += dloss.item()
        n += 1
    return dict(loss=tot / n, bce=bce_s / n, dice_loss=dice_s / n, n_batches=n,
                seconds=time.time() - t0)


@torch.no_grad()
def evaluate(model, loader, loss_fn, device, amp, ds):
    """Predict every item of a non-shuffled loader of a CachedSeg dataset that has 369 masks.
    Returns (summary dict for all images, per-image DataFrame)."""
    model.eval()
    t0 = time.time()
    rows = {k: [] for k in ('idx', 'tp224', 'fp224', 'fn224', 'tn224',
                            'tp369', 'fp369', 'fn369', 'gt224', 'pred224', 'gt369', 'pred369')}
    loss_sum = 0.0
    n_items = 0
    for x, y, i in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=amp and device.type == 'cuda'):
            logits = model(x)
        logits = logits.float()
        loss, _, _ = loss_fn(logits, y)
        loss_sum += loss.item() * x.size(0)
        n_items += x.size(0)
        # --- B: at 224 against the resized mask
        p224 = logits > 0
        g224 = y > 0.5
        tp, fp, fn, tn = confusion_counts(p224, g224)
        rows['tp224'].append(tp); rows['fp224'].append(fp)
        rows['fn224'].append(fn); rows['tn224'].append(tn)
        rows['gt224'].append(g224.sum((1, 2, 3)).cpu().numpy())
        rows['pred224'].append(p224.sum((1, 2, 3)).cpu().numpy())
        # --- A: up-sample to 369 and compare with the ORIGINAL mask
        up = F.interpolate(logits, size=(ORIG_SIZE, ORIG_SIZE), mode='bilinear', align_corners=False)
        p369 = up > 0
        g369 = torch.from_numpy(ds.mask369(i.numpy())).to(device)[:, None] > 0
        tp, fp, fn, _ = confusion_counts(p369, g369)
        rows['tp369'].append(tp); rows['fp369'].append(fp); rows['fn369'].append(fn)
        rows['gt369'].append(g369.sum((1, 2, 3)).cpu().numpy())
        rows['pred369'].append(p369.sum((1, 2, 3)).cpu().numpy())
        rows['idx'].append(i.numpy())
    cat = {k: np.concatenate(v) for k, v in rows.items()}
    per = ds.df.iloc[cat['idx']].reset_index(drop=True).copy()
    for k, v in cat.items():
        per[k] = v
    for k, v in scores_from_counts(per.tp369, per.fp369, per.fn369).items():
        per[k + '369'] = v
    for k, v in scores_from_counts(per.tp224, per.fp224, per.fn224).items():
        per[k + '224'] = v
    summ = full_summary(per)
    summ['loss'] = loss_sum / max(n_items, 1)
    summ['seconds'] = time.time() - t0
    return summ, per
```

### 8.13 `fetch_weights.py`

```python
"""STEP 2 of TDF-004: download and check the TWO allowed ImageNet weight files (nothing else).

  weights\\swin_tiny_patch4_window7_224.pth   (Swin-T, for T2)
      114,342,173 bytes, SHA-256 9f71c168...590ad3
  weights\\resnet50-0676ba61.pth              (torchvision ResNet-50 IMAGENET1K_V1, for T3)
      102,530,333 bytes, SHA-256 0676ba61...e722fb8a (amendment A1: full hash fixed)
Both are then opened with torch.load(weights_only=True) (tensors only, no code executed), their
structure is checked, and each is LOADED into its real model with the TDF-004 loading rule:
  Swin-T    {'model': 190 tensors, head.weight 1000 x 768}; into Swin-Unet: 217 loaded
            (130 encoder, 87 decoder), 0 shape mismatches, 21 decoder-only keys not loaded
  ResNet-50 267 tensors (old format, no BatchNorm counters), fc.weight 1000 x 2048; strict=True into
            the dilated resnet50: 265 backbone tensors, 53 BatchNorm counters not in the file
            (they keep the model's value 0)

A file that already exists is not downloaded again, only checked. If the download fails (no internet,
proxy), the user may download the same URL with a browser and put the file into weights\\ ; then run
this script again (it only checks). Writes weights\\weights_manifest.json.

Usage:
  python fetch_weights.py                  (download if missing, then check)
  python fetch_weights.py --check-only 1   (never download)
"""
import argparse
import os
import sys
import time
import urllib.request

from s4lib.common import WEIGHTS_DIR, save_json, sha256_file
from s4lib.models.deeplab import make_resnet50_dilated
from s4lib.models.swin_unet import SwinUnet
from s4lib.pretrained import (EXPECTED_RESNET, EXPECTED_SWIN, RESNET_BYTES, RESNET_FILE, RESNET_SHA256,
                              RESNET_URL, SWIN_BYTES, SWIN_FILE, SWIN_SHA256, SWIN_URL, check_report,
                              load_checkpoint, load_resnet50_imagenet, load_swin_imagenet)


def download(url, path):
    tmp = path + '.part'
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (TDF-004 fetch_weights)'})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, 'wb') as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, path)
    print(f'downloaded {os.path.basename(path)} in {time.time() - t0:.0f} s', flush=True)


def check_hash(name, path, size_expected, sha_expected):
    size = os.path.getsize(path)
    digest = sha256_file(path)
    problems = []
    if size != size_expected:
        problems.append(f'{name}: size {size}, expected {size_expected}')
    if digest != sha_expected:
        problems.append(f'{name}: SHA-256 {digest}, expected {sha_expected}')
    return size, digest, problems


def check_swin(path):
    size, digest, problems = check_hash(SWIN_FILE, path, SWIN_BYTES, SWIN_SHA256)
    load = {}
    if not problems:
        ck = load_checkpoint(path)
        sd = ck.get('model', {}) if isinstance(ck, dict) else {}
        head = tuple(sd['head.weight'].shape) if 'head.weight' in sd else None
        if len(sd) != 190 or head != (1000, 768):
            problems.append(f'{SWIN_FILE}: unexpected content ({len(sd)} tensors)')
        else:
            load = load_swin_imagenet(SwinUnet().swin_unet, path)
            problems += [f'{SWIN_FILE} loading: {d}' for d in check_report(load, EXPECTED_SWIN)]
            load = {k: v for k, v in load.items() if k in EXPECTED_SWIN}
    return dict(file=SWIN_FILE, url=SWIN_URL, bytes=size, sha256=digest, loading=load), problems


def check_resnet(path):
    size, digest, problems = check_hash(RESNET_FILE, path, RESNET_BYTES, RESNET_SHA256)
    load = {}
    if not problems:
        sd = load_checkpoint(path)
        fc = tuple(sd['fc.weight'].shape) if 'fc.weight' in sd else None
        if len(sd) != EXPECTED_RESNET['n_checkpoint'] or fc != (1000, 2048):
            problems.append(f'{RESNET_FILE}: unexpected content ({len(sd)} tensors)')
        else:
            resnet = make_resnet50_dilated()
            try:
                load = load_resnet50_imagenet(resnet, path)
            except Exception as e:  # noqa: BLE001
                problems.append(f'{RESNET_FILE}: strict loading failed: {type(e).__name__}: {str(e)[:300]}')
            if load:
                problems += [f'{RESNET_FILE} loading: {d}' for d in check_report(load, EXPECTED_RESNET)]
                counters = sorted({int(m.num_batches_tracked) for m in resnet.modules()
                                   if hasattr(m, 'num_batches_tracked') and m.num_batches_tracked is not None})
                if counters != [0]:
                    problems.append(f'{RESNET_FILE}: BatchNorm counters after loading {counters}, expected [0]')
                load = {k: v for k, v in load.items() if k in EXPECTED_RESNET}
    return dict(file=RESNET_FILE, url=RESNET_URL, bytes=size, sha256=digest, loading=load), problems


def main(argv=None):
    p = argparse.ArgumentParser(description='Download and check the two ImageNet weight files (TDF-004)')
    p.add_argument('--weights-dir', default=WEIGHTS_DIR)
    p.add_argument('--check-only', type=int, default=0)
    args = p.parse_args(argv)
    os.makedirs(args.weights_dir, exist_ok=True)
    items, problems = [], []
    for name, url, checker in ((SWIN_FILE, SWIN_URL, check_swin), (RESNET_FILE, RESNET_URL, check_resnet)):
        path = os.path.join(args.weights_dir, name)
        if not os.path.isfile(path):
            if args.check_only:
                problems.append(f'{name}: missing (check-only mode)')
                continue
            try:
                download(url, path)
            except Exception as e:  # noqa: BLE001
                problems.append(f'{name}: download failed: {type(e).__name__}: {e}')
                continue
        info, prob = checker(path)
        items.append(info)
        problems += prob
        print(f'{name}: {info["bytes"]} bytes, SHA-256 {info["sha256"]}', '-> OK' if not prob else '-> PROBLEM')
        if info['loading']:
            print('  loading: ' + ', '.join(f'{k} {v}' for k, v in info['loading'].items()))
    save_json(dict(files=items, problems=problems, result='PASS' if not problems else 'STOP'),
              os.path.join(args.weights_dir, 'weights_manifest.json'))
    if problems:
        for q in problems:
            print('  ' + q)
        print('STOP: weight files not accepted (see above). Do not train T2/T3.')
        return 1
    print('weights: PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
```

### 8.14 `build_cache.py`

```python
"""Build a 224 cache (TDF-002 format). In TDF-004 this is used for the TEST split at milestone M4
(train/val come from the TDF-002 cache, read-only) and for the fake-data smoke test.

Input : the TDF-001 index (D:\\Rice_Sci\\code\\seg2d\\outputs\\01_index\\index.csv), read only.
Rows  : split == --split and excluded == False, sorted by pid, sequence, slice.
        Test: additionally the 2 byte-identical images of s4lib.common.TEST_EXCLUDE are dropped
        (BreaDM-Be-2102 slice 29, VIBRANT+C4 = VIBRANT+C5): 6,851 -> 6,849 images. The script
        checks that both rows exist and that their image files are byte-identical (else STOP).
        Test needs --test-key (only run_all.bat's M4 block passes it).
Per row (s4lib.data, identical to TDF-002):
  image  -> uint8 224 x 224   (PIL bilinear)
  mask   -> {0,1} 224 x 224   (threshold 0.5, bilinear on 0/255, threshold 0.5)
  mask   -> {0,1} 369 x 369   (val/test only: the ORIGINAL mask for the primary metric)
Outputs in --cache-dir (default cache_test):
  <split>_img224.npy, <split>_msk224.npy, [<split>_msk369.npy], <split>_meta.csv,
  norm_stats.json (train only), cache_report_<split>.md
No intensity statistic of the test images is computed.

Usage (M4, inside run_all.bat):  python build_cache.py --split test --test-key <key>
STEP 0 metadata check (no key; reads only index rows and the SHA-256 of the 2 duplicate files, no
image is decoded, as the TDF-002 M0 check):  python build_cache.py --split test --check-exclusions 1
"""
import argparse
import os
import sys
import time

import numpy as np

from s4lib.common import (EXPECTED_IMAGES, NET_SIZE, ORIG_SIZE, TDF001_INDEX, TEST_CACHE,
                          TEST_EXCLUDE, assert_split_open, read_index, save_json, sha256_file)
from s4lib.data import read_image, read_mask, resize_image, resize_mask


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='Build a 224 cache (TDF-004)')
    p.add_argument('--split', required=True, choices=['train', 'val', 'test'])
    p.add_argument('--index-csv', default=TDF001_INDEX)
    p.add_argument('--cache-dir', default=TEST_CACHE)
    p.add_argument('--test-key', default='')
    p.add_argument('--no-count-check', type=int, default=0, help='1 = fake data only')
    p.add_argument('--check-exclusions', type=int, default=0,
                   help='1 = only check that the TEST_EXCLUDE rows exist and are byte-identical, then exit')
    return p.parse_args(argv)


def check_exclusions(index_csv):
    """Metadata only: test row count and the two TEST_EXCLUDE files (names + SHA-256)."""
    idx = read_index(index_csv)
    df = idx[(idx.split == 'test') & (~idx.excluded.astype(bool))].reset_index(drop=True)
    kept, n = drop_test_duplicates(df, strict=True)
    print(f'test rows in index: {len(df)}; TEST_EXCLUDE rows found and byte-identical: {n}; '
          f'test images after exclusion: {len(kept)}')
    if len(kept) != EXPECTED_IMAGES['test']:
        sys.exit(f'STOP: {len(kept)} test images after exclusion, expected {EXPECTED_IMAGES["test"]}')
    print('exclusion check: PASS')
    return 0


def drop_test_duplicates(df, strict):
    """Remove the TEST_EXCLUDE rows. strict: both rows must exist and be byte-identical."""
    key = list(zip(df.pid, df.sequence, df.slice.astype(int)))
    hit = np.array([k in TEST_EXCLUDE for k in key])
    if strict:
        if hit.sum() != len(TEST_EXCLUDE):
            sys.exit(f'STOP: found {int(hit.sum())} of the {len(TEST_EXCLUDE)} test rows to exclude')
        digests = {sha256_file(p) for p in df.loc[hit, 'img_path']}
        if len(digests) != 1:
            sys.exit('STOP: the test images listed in TEST_EXCLUDE are not byte-identical')
    return df.loc[~hit].reset_index(drop=True), int(hit.sum())


def main(argv=None):
    args = parse_args(argv)
    if args.check_exclusions:
        if args.split != 'test':
            sys.exit('STOP: --check-exclusions is only for --split test')
        return check_exclusions(args.index_csv)
    assert_split_open(args.split, args.test_key)
    os.makedirs(args.cache_dir, exist_ok=True)
    t0 = time.time()
    idx = read_index(args.index_csv)
    df = idx[(idx.split == args.split) & (~idx.excluded.astype(bool))]
    df = df.sort_values(['pid', 'sequence', 'slice']).reset_index(drop=True)
    n_dropped = 0
    if args.split == 'test':
        df, n_dropped = drop_test_duplicates(df, strict=not args.no_count_check)
    n = len(df)
    if not args.no_count_check and n != EXPECTED_IMAGES[args.split]:
        sys.exit(f'STOP: {n} {args.split} rows, expected {EXPECTED_IMAGES[args.split]}')

    pre = os.path.join(args.cache_dir, args.split)
    img = np.lib.format.open_memmap(pre + '_img224.npy', 'w+', np.uint8, (n, NET_SIZE, NET_SIZE))
    msk = np.lib.format.open_memmap(pre + '_msk224.npy', 'w+', np.uint8, (n, NET_SIZE, NET_SIZE))
    keep369 = args.split != 'train'
    m369 = (np.lib.format.open_memmap(pre + '_msk369.npy', 'w+', np.uint8, (n, ORIG_SIZE, ORIG_SIZE))
            if keep369 else None)
    gt369 = np.zeros(n, np.int64)
    gt224 = np.zeros(n, np.int64)
    s1 = s2 = 0.0
    for i, r in enumerate(df.itertuples()):
        a = resize_image(read_image(r.img_path), NET_SIZE)
        m = read_mask(r.mask_path)
        m2 = resize_mask(m, NET_SIZE)
        img[i] = a
        msk[i] = m2
        if keep369:
            m369[i] = m
        gt369[i] = int(m.sum())
        gt224[i] = int(m2.sum())
        if args.split == 'train':
            x = a.astype(np.float64) / 255.0
            s1 += x.sum()
            s2 += (x * x).sum()
        if (i + 1) % 2000 == 0:
            print(f'{i + 1}/{n} ({time.time() - t0:.0f} s)', flush=True)
    img.flush(); msk.flush()
    if keep369:
        m369.flush()

    meta = df[['pid', 'cls', 'sequence', 'slice']].copy()
    meta['gt369'] = gt369
    meta['gt224'] = gt224
    meta.to_csv(pre + '_meta.csv', index=False)
    if args.split == 'train':
        npx = n * NET_SIZE * NET_SIZE
        mean = s1 / npx
        std = float(np.sqrt(s2 / npx - mean * mean))
        save_json(dict(mean=float(mean), std=std, n_images=n, size=NET_SIZE),
                  os.path.join(args.cache_dir, 'norm_stats.json'))
    L = [f'# Cache report: {args.split}', '', f'- images: {n}',
         f'- patients: {meta.pid.nunique()}',
         f'- duplicate images dropped (TEST_EXCLUDE): {n_dropped}',
         f'- original masks empty: {int((gt369 == 0).sum())}',
         f'- masks empty after resizing to 224: {int((gt224 == 0).sum())}',
         f'- seconds: {time.time() - t0:.0f}']
    with open(os.path.join(args.cache_dir, f'cache_report_{args.split}.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))
    return 0


if __name__ == '__main__':
    sys.exit(main())
```

### 8.15 `sanity_overfit.py`

```python
"""STEP 4 of TDF-004: can each NEW architecture learn at all on our data? (code check, not tuning)

For one model (random initialisation): 32 fixed training images from the TDF-002 cache (no
augmentation), 1000 steps, batch 8, Adam lr 1e-3, BCE + Dice, AMP. Every 200 steps: Dice at 224
on the SAME 32 images (eval mode). PASS if the final image-mean Dice (224) >= 0.20.
A broken model (wrong output size/orientation, no gradient, empty output) stays near Dice 0: tumours
are 0.18 % of the pixels, so even predicting everything as tumour gives Dice < 0.01.
The threshold is deliberately low (amendment A2; was 0.50): DeepLabV3 predicts at 1/8 resolution and
cannot reach the U-Net's 0.98 on 2-10 px tumours, and a randomly initialised Swin-Unet may learn
slowly in 1000 Adam steps. The value reached is recorded for the report. On FAIL: report, do not tune.

Usage:  python sanity_overfit.py --model unext   (also: deeplabv3, swin_unet; unet was checked in TDF-002)
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch

from s4lib.common import SEED, TDF002_CACHE, set_seed
from s4lib.data import CachedSeg
from s4lib.engine import make_loader
from s4lib.losses import BCEDiceLoss
from s4lib.metrics import confusion_counts, scores_from_counts
from s4lib.models import MODELS, build_model


@torch.no_grad()
def dice224(model, loader, device, amp):
    model.eval()
    tps, fps, fns = [], [], []
    for x, y, _ in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=amp and device.type == 'cuda'):
            z = model(x.to(device)).float()
        tp, fp, fn, _ = confusion_counts(z > 0, y.to(device) > 0.5)
        tps.append(tp); fps.append(fp); fns.append(fn)
    return float(scores_from_counts(np.concatenate(tps), np.concatenate(fps),
                                    np.concatenate(fns))['dice'].mean())


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, choices=MODELS)
    p.add_argument('--cache-dir', default=TDF002_CACHE)
    p.add_argument('--out-dir', default=os.path.join('outputs', 'm_logs'))
    p.add_argument('--n-images', type=int, default=32)
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--threshold', type=float, default=0.20)
    args = p.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = device.type == 'cuda'
    ds = CachedSeg(args.cache_dir, 'train', augment=False, subset=args.n_images)
    dl = make_loader(ds, 8, True, 0)
    dl_eval = make_loader(ds, 8, False, 0)
    model, _ = build_model(args.model, 'scratch')
    model = model.to(device)
    loss_fn = BCEDiceLoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    progress, step, d = [], 0, 0.0
    while step < args.steps:
        for x, y, _ in dl:
            model.train()
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss, _, _ = loss_fn(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            step += 1
            if step % 200 == 0 or step == args.steps:
                d = dice224(model, dl_eval, device, amp)
                progress.append((step, round(loss.item(), 5), round(d, 5)))
                print(f'{args.model} step {step} loss {loss.item():.4f} Dice(224) {d:.4f}', flush=True)
            if step >= args.steps:
                break
    with open(os.path.join(args.out_dir, f'overfit_{args.model}.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['step', 'last_batch_loss', 'dice224'])
        w.writerows(progress)
    ok = d >= args.threshold
    print(f'overfit {args.model}: Dice (224) on {len(ds)} training images {d:.4f} -> ' + ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
```

### 8.16 `train.py`

```python
"""Train one TDF-004 run: U1, T1, T2, T3, T4 or T5 (s4lib.common.RUNS).

  U1 U-Net (scratch)    T1 UNeXt (scratch)        T2 Swin-Unet (ImageNet Swin-T)
  T3 DeepLabV3 (ImageNet ResNet-50)   T4 DeepLabV3 (scratch)   T5 Swin-Unet (scratch)

Data: TDF-002 cache (read-only): 20,346 train / 1,989 val images, 17 sequences, 224 x 224,
training augmentation scale 0.9-1.1 + crop/pad + horizontal flip (s4lib.data).
Recipe (s4lib.engine, identical for every run): SGD 0.01, momentum 0.9, wd 1e-4, 1 warm-up epoch,
poly 0.9 to 0 at epoch 40; batch 16 (drop_last); BCE + Dice; AMP; seed 42; 4 workers.
Every epoch: validation loss and scores (A at 369 = primary, B paper-style at 224), all 17 sequences.
  best.pt  <- highest validation patient-macro Dice (369); ties keep the earlier epoch
  late early stopping <- from epoch 30: stop when no new best for 5 epochs
  safety stop <- validation patient Dice < 0.05 at epoch 10 (exit code 2; the run still counts)
TEST IS NEVER READ.

--resume auto (default): summary.json exists -> nothing to do; last.pt exists -> continue;
otherwise start. So the same command can simply be run again after a power cut.
Exit codes: 0 finished (completed / late_stop), 2 safety stop, 4 pretrained-weight check failed,
anything else = failure (exception).

Usage:
  python train.py --run T2
  python train.py --run T3 --run-dir outputs\\probes\\T3 --max-epochs 2      (probe, STEP 6)
"""
import argparse
import csv
import os
import platform
import sys
import time

import torch

from s4lib.common import (EXPECTED_IMAGES, RUNS, RUNS_DIR, SEED, SPEC, TDF002_CACHE, WEIGHTS_DIR,
                          load_json, save_json, set_seed, sha256_file)
from s4lib.data import CachedSeg
from s4lib.engine import (BATCH_SIZE, LATE_STOP_PATIENCE, LATE_STOP_START, MAX_EPOCHS, RECIPE,
                          SAFETY_DICE, SAFETY_EPOCH, evaluate, late_stop, make_loader, make_optimizer,
                          make_scheduler, train_one_epoch)
from s4lib.losses import BCEDiceLoss
from s4lib.models import EXPECTED_PARAMS, build_model, count_parameters, expected_report
from s4lib.pretrained import RESNET_FILE, SWIN_FILE, check_report

LOG_COLS = ['epoch', 'lr', 'train_loss', 'train_bce', 'train_dice_loss', 'val_loss',
            'A_dice_patient', 'A_dice_image', 'A_iou_patient', 'A_precision_patient',
            'A_recall_patient', 'B_dsc', 'B_miou', 'B_ppv', 'epochs_since_best',
            'train_seconds', 'val_seconds', 'peak_mem_mb', 'best']


def verify_manifest(weights_dir, model_name):
    """'' if fetch_weights.py passed and the weight file still has the recorded SHA-256."""
    man = os.path.join(weights_dir, 'weights_manifest.json')
    if not os.path.isfile(man):
        return f'{man} not found.'
    m = load_json(man)
    if m.get('result') != 'PASS':
        return f'{man} does not say PASS.'
    name = SWIN_FILE if model_name == 'swin_unet' else RESNET_FILE
    rec = {f['file']: f['sha256'] for f in m.get('files', [])}
    path = os.path.join(weights_dir, name)
    if name not in rec or not os.path.isfile(path) or sha256_file(path) != rec[name]:
        return f'{name} is missing or differs from weights_manifest.json.'
    return ''


def safe_save(obj, path):
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='Train one TDF-004 run')
    p.add_argument('--run', required=True, choices=sorted(RUNS))
    p.add_argument('--cache-dir', default=TDF002_CACHE)
    p.add_argument('--stats', default='', help='norm_stats.json (default: <cache-dir>/norm_stats.json)')
    p.add_argument('--weights-dir', default=WEIGHTS_DIR)
    p.add_argument('--run-dir', default='')
    p.add_argument('--resume', default='auto', choices=['auto', 'no'])
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--amp', type=int, default=1)
    # probe / smoke-test options (0 = frozen default)
    p.add_argument('--max-epochs', type=int, default=0)
    p.add_argument('--subset-train', type=int, default=0)
    p.add_argument('--subset-val', type=int, default=0)
    p.add_argument('--max-train-batches', type=int, default=0)
    p.add_argument('--batch-size', type=int, default=0)
    p.add_argument('--no-count-check', type=int, default=0, help='1 = fake data only')
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    spec = RUNS[args.run]
    run_dir = args.run_dir or os.path.join(RUNS_DIR, args.run)
    os.makedirs(run_dir, exist_ok=True)
    summary_path = os.path.join(run_dir, 'summary.json')
    last_path = os.path.join(run_dir, 'last.pt')
    if args.resume == 'auto' and os.path.isfile(summary_path):
        print(f'{args.run}: summary.json exists, run already finished -> nothing to do')
        return 0
    resume = args.resume == 'auto' and os.path.isfile(last_path)

    epochs = args.max_epochs or MAX_EPOCHS
    bs = args.batch_size or BATCH_SIZE
    set_seed(SEED)
    torch.backends.cudnn.benchmark = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        print('WARNING: CUDA not available, running on CPU (only acceptable for the fake-data test).')
    amp = bool(args.amp) and device.type == 'cuda'

    # ---- model (ImageNet weights are loaded here for T2 / T3, then checked)
    if spec['init'] == 'imagenet' and not args.no_count_check:
        bad = verify_manifest(args.weights_dir, spec['model'])
        if bad:
            print('STOP: ' + bad + ' Run fetch_weights.py first.')
            return 4
    model, report = build_model(spec['model'], spec['init'], args.weights_dir)
    n_params = count_parameters(model)
    problems = check_report(report, expected_report(spec['model'], spec['init']))
    if n_params != EXPECTED_PARAMS[spec['model']]:
        problems.append(f'parameters {n_params}, expected {EXPECTED_PARAMS[spec["model"]]}')
    save_json(report, os.path.join(run_dir, 'init_report.json'))
    if problems:
        print('STOP: model / pretrained-weight check failed: ' + '; '.join(problems))
        return 4
    model = model.to(device)

    # ---- data
    stats = args.stats or os.path.join(args.cache_dir, 'norm_stats.json')
    ds_tr = CachedSeg(args.cache_dir, 'train', augment=True, subset=args.subset_train, stats_path=stats)
    ds_va = CachedSeg(args.cache_dir, 'val', augment=False, subset=args.subset_val, stats_path=stats)
    if not args.no_count_check and not args.subset_train and not args.subset_val:
        if len(ds_tr) != EXPECTED_IMAGES['train'] or len(ds_va) != EXPECTED_IMAGES['val']:
            print(f'STOP: {len(ds_tr)} train / {len(ds_va)} val images, expected '
                  f'{EXPECTED_IMAGES["train"]} / {EXPECTED_IMAGES["val"]} (wrong --cache-dir?)')
            return 4
    dl_tr = make_loader(ds_tr, bs, True, args.num_workers, drop_last=True)
    dl_va = make_loader(ds_va, bs, False, args.num_workers)
    steps = len(dl_tr) if not args.max_train_batches else min(len(dl_tr), args.max_train_batches)

    loss_fn = BCEDiceLoss(smooth=1.0)
    opt = make_optimizer(model)
    sched = make_scheduler(opt, steps, epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)

    start, best_dice, best_epoch, train_seconds = 1, -1.0, 0, 0.0
    if resume:
        ck = torch.load(last_path, map_location=device, weights_only=False)
        if ck['run'] != args.run:
            print(f'STOP: {last_path} belongs to run {ck["run"]}, not {args.run}')
            return 4
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        sched.load_state_dict(ck['scheduler'])
        scaler.load_state_dict(ck['scaler'])
        start, best_dice, best_epoch = ck['epoch'] + 1, ck['best_dice'], ck['best_epoch']
        train_seconds = ck.get('train_seconds', 0.0)
        print(f'{args.run}: resumed after epoch {ck["epoch"]} (best {best_dice:.4f} at {best_epoch})')
    else:
        cfg = dict(vars(args), spec=SPEC, run_spec=spec, recipe=RECIPE, max_epochs=epochs, batch_size=bs,
                   late_stop=dict(start=LATE_STOP_START, patience=LATE_STOP_PATIENCE),
                   safety=dict(epoch=SAFETY_EPOCH, dice=SAFETY_DICE), steps_per_epoch=steps,
                   n_train=len(ds_tr), n_val=len(ds_va), n_params=n_params, init_report=report,
                   device=str(device), gpu=torch.cuda.get_device_name(0) if device.type == 'cuda' else '',
                   amp=amp, torch=torch.__version__, python=platform.python_version(),
                   norm_stats=load_json(stats))
        save_json(cfg, os.path.join(run_dir, 'config.json'))
        with open(os.path.join(run_dir, 'log.csv'), 'w', newline='') as f:
            csv.writer(f).writerow(LOG_COLS)
    print(f'{args.run} ({spec["model"]}, {spec["init"]}): train {len(ds_tr)} images, val {len(ds_va)} images, '
          f'{n_params:,} parameters, {steps} steps/epoch, max {epochs} epochs, device {device}, amp {amp}',
          flush=True)

    reason, epoch = 'completed', start - 1
    for epoch in range(start, epochs + 1):
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        lr = opt.param_groups[0]['lr']
        tr = train_one_epoch(model, dl_tr, loss_fn, opt, scaler, device, amp, sched,
                             max_batches=args.max_train_batches)
        va, per = evaluate(model, dl_va, loss_fn, device, amp, ds_va)
        train_seconds += tr['seconds'] + va['seconds']
        peak = torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == 'cuda' else 0.0
        is_best = va['A_dice_patient'] > best_dice
        if is_best:
            best_dice, best_epoch = va['A_dice_patient'], epoch
            safe_save({'model': model.state_dict(), 'epoch': epoch, 'val': va, 'run': args.run,
                       'model_name': spec['model'], 'init': spec['init']},
                      os.path.join(run_dir, 'best.pt'))
            per.to_csv(os.path.join(run_dir, 'val_per_image_best.csv'), index=False)
        safe_save({'model': model.state_dict(), 'optimizer': opt.state_dict(),
                   'scheduler': sched.state_dict(), 'scaler': scaler.state_dict(), 'epoch': epoch,
                   'best_dice': best_dice, 'best_epoch': best_epoch, 'train_seconds': train_seconds,
                   'run': args.run}, last_path)
        row = [epoch, lr, tr['loss'], tr['bce'], tr['dice_loss'], va['loss'],
               va['A_dice_patient'], va['A_dice_image'], va['A_iou_patient'], va['A_precision_patient'],
               va['A_recall_patient'], va['B_dsc'], va['B_miou'], va['B_ppv'], epoch - best_epoch,
               round(tr['seconds'], 1), round(va['seconds'], 1), round(peak, 0), int(is_best)]
        with open(os.path.join(run_dir, 'log.csv'), 'a', newline='') as f:
            csv.writer(f).writerow(row)
        print(f'{args.run} epoch {epoch:3d} lr {lr:.2e} train {tr["loss"]:.4f} val {va["loss"]:.4f} '
              f'diceA_pat {va["A_dice_patient"]:.4f} dscB {va["B_dsc"]:.4f} best {best_dice:.4f}@{best_epoch} '
              f'time {tr["seconds"]:.0f}+{va["seconds"]:.0f}s mem {peak:.0f}MB' + (' *best*' if is_best else ''),
              flush=True)
        if epoch == SAFETY_EPOCH and va['A_dice_patient'] < SAFETY_DICE:
            reason = 'safety_stop'
            break
        if late_stop(epoch, best_epoch):
            reason = 'late_stop'
            break

    save_json({'run': args.run, 'model': spec['model'], 'init': spec['init'], 'n_params': n_params,
               'best_epoch': best_epoch, 'best_dice_patient_369': best_dice, 'last_epoch': epoch,
               'stop_reason': reason, 'max_epochs': epochs, 'train_hours': round(train_seconds / 3600, 3),
               'finished': time.strftime('%Y-%m-%d %H:%M:%S')}, summary_path)
    print(f'{args.run} done ({reason}) at epoch {epoch}. best validation patient Dice (369) '
          f'{best_dice:.4f} at epoch {best_epoch}')
    if reason == 'safety_stop':
        print(f'NOTE: validation patient Dice < {SAFETY_DICE} at epoch {SAFETY_EPOCH}: the run is kept '
              'as a result (the model did not learn). Report it to Claude.')
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
```

### 8.17 `evaluate.py`

```python
"""Evaluate best.pt of one run (TDF-004). Validation, or test ONCE at milestone M4.

Runs: E0 (TDF-002 R2 best.pt, read-only, U-Net) and U1, T1-T5 (outputs\\runs\\<run>\\best.pt).
A training run is evaluated only if its training has finished (summary.json exists).

Outputs in outputs\\runs\\<run>\\eval_<split>\\:
  per_image.csv   pid, cls, sequence, slice, gt369, pred369, tp/fp/fn at 369, dice369, iou369,
                  precision369, recall369, gt224, pred224, dice224
  summary.json    'all17': A (369, image/patient-macro) + B (paper-style DSC, mIoU, PPV at 224)
                  'sub2' : the same for the SUB2 images only
TEST ONCE: for --split test, if eval_test\\summary.json already exists the script does nothing
(prints 'already tested') - the test result of a run is never recomputed or overwritten.

Usage:
  python evaluate.py --run T2                    (validation)
  python evaluate.py --run T2 --split test --test-key <key>   (M4 only, inside run_all.bat)
"""
import argparse
import os
import sys

import torch

from s4lib.common import (EXPECTED_IMAGES, REFERENCE_RUNS, RUNS, RUNS_DIR, TDF002_CACHE, TDF002_STATS,
                          TEST_CACHE, load_json, save_json)
from s4lib.data import CachedSeg
from s4lib.engine import BATCH_SIZE, evaluate, make_loader
from s4lib.losses import BCEDiceLoss
from s4lib.metrics import full_summary
from s4lib.models import build_model

PER_COLS = ['pid', 'cls', 'sequence', 'slice', 'gt369', 'pred369', 'tp369', 'fp369', 'fn369',
            'dice369', 'iou369', 'precision369', 'recall369', 'gt224', 'pred224', 'dice224']


def main(argv=None):
    p = argparse.ArgumentParser(description='Evaluate a TDF-004 run')
    p.add_argument('--run', required=True, choices=sorted(list(RUNS) + list(REFERENCE_RUNS)))
    p.add_argument('--split', default='val', choices=['val', 'test'])
    p.add_argument('--test-key', default='')
    p.add_argument('--cache-dir', default='')
    p.add_argument('--stats', default=TDF002_STATS)
    p.add_argument('--runs-dir', default=RUNS_DIR)
    p.add_argument('--ckpt', default='', help='override the checkpoint (fake-data test of E0 only)')
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--amp', type=int, default=1)
    p.add_argument('--no-count-check', type=int, default=0, help='1 = fake data only')
    args = p.parse_args(argv)

    out = os.path.join(args.runs_dir, args.run, f'eval_{args.split}')
    if args.split == 'test' and os.path.isfile(os.path.join(out, 'summary.json')):
        print(f'{args.run}: already tested once ({out}) -> not repeated')
        return 0
    if args.run in REFERENCE_RUNS:
        spec = REFERENCE_RUNS[args.run]
        ckpt_path = args.ckpt or spec['ckpt']
    else:
        spec = RUNS[args.run]
        if not os.path.isfile(os.path.join(args.runs_dir, args.run, 'summary.json')):
            print(f'STOP: {args.run} has not finished training (no summary.json)')
            return 1
        ckpt_path = args.ckpt or os.path.join(args.runs_dir, args.run, 'best.pt')
    cache_dir = args.cache_dir or (TDF002_CACHE if args.split == 'val' else TEST_CACHE)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = bool(args.amp) and device.type == 'cuda'
    ds = CachedSeg(cache_dir, args.split, augment=False, test_key=args.test_key, stats_path=args.stats)
    if not args.no_count_check and len(ds) != EXPECTED_IMAGES[args.split]:
        print(f'STOP: {len(ds)} {args.split} images, expected {EXPECTED_IMAGES[args.split]}')
        return 1
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model, _ = build_model(spec['model'], 'scratch')       # weights come from the checkpoint
    model.load_state_dict(ck['model'], strict=True)
    model = model.to(device)
    dl = make_loader(ds, BATCH_SIZE, False, args.num_workers)
    summ_all, per = evaluate(model, dl, BCEDiceLoss(), device, amp, ds)
    sub2 = per[per.sequence == 'SUB2']
    summary = dict(run=args.run, model=spec['model'], init=spec['init'], split=args.split,
                   checkpoint=ckpt_path, epoch=int(ck['epoch']), all17=summ_all,
                   sub2=full_summary(sub2) if len(sub2) else {})
    os.makedirs(out, exist_ok=True)
    per = per.set_index('idx').sort_index()
    per[PER_COLS].to_csv(os.path.join(out, 'per_image.csv'), index=False)
    save_json(summary, os.path.join(out, 'summary.json'))
    a, s = summary['all17'], summary['sub2']
    print(f'{args.run} {args.split} (epoch {summary["epoch"]}): all 17 sequences: patient Dice '
          f'{a["A_dice_patient"]:.4f} | DSC {a["B_dsc"]:.4f} mIoU {a["B_miou"]:.4f} PPV {a["B_ppv"]:.4f} '
          f'({a["A_n_images"]} images, {a["A_n_patients"]} patients)')
    if s:
        print(f'{args.run} {args.split}: SUB2 only: patient Dice {s["A_dice_patient"]:.4f} | DSC {s["B_dsc"]:.4f} '
              f'mIoU {s["B_miou"]:.4f} PPV {s["B_ppv"]:.4f} ({s["A_n_images"]} images)')
    print('written to', out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
```

### 8.18 `compare.py`

```python
"""Comparison table of all TDF-004 runs (and E0) on one split. Reads only eval_<split> outputs.

Columns per run: model, init, parameters, epochs trained, best epoch, stop reason, training hours,
  all 17 sequences: patient Dice (369, primary) | paper-style DSC, mIoU, PPV (224)
  SUB2 only:        patient Dice (369)          | paper-style DSC (224)
  vs U1 (same recipe, U-Net): mean per-patient difference in patient Dice (all 17 sequences),
  95 % bootstrap CI over patients (2,000 resamples, seed 42), and patients where the run is better.
With one seed per model and 19 validation / 47 test patients these differences are descriptive.

Outputs: outputs\\compare_<split>.csv and outputs\\compare_<split>.md (also printed).
Usage:  python compare.py --split val     |     python compare.py --split test
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

from s4lib.common import REPORT_ORDER, RUNS_DIR, SEED, load_json
from s4lib.metrics import patient_dice
from s4lib.models import EXPECTED_PARAMS

REFERENCE = 'U1'
N_BOOT = 2000


def bootstrap_diff(a, b, n_boot=N_BOOT, seed=SEED):
    """a, b: per-patient values (same patients, same order). Mean of a - b and 95 % percentile CI."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main(argv=None):
    p = argparse.ArgumentParser(description='Compare TDF-004 runs')
    p.add_argument('--split', default='val', choices=['val', 'test'])
    p.add_argument('--runs-dir', default=RUNS_DIR)
    p.add_argument('--out-dir', default='outputs')
    args = p.parse_args(argv)
    rows, missing, per_pat = [], [], {}
    for run in REPORT_ORDER:
        ev = os.path.join(args.runs_dir, run, f'eval_{args.split}')
        if not os.path.isfile(os.path.join(ev, 'summary.json')):
            missing.append(run)
            continue
        s = load_json(os.path.join(ev, 'summary.json'))
        tr_path = os.path.join(args.runs_dir, run, 'summary.json')
        tr = load_json(tr_path) if os.path.isfile(tr_path) else {}
        per = pd.read_csv(os.path.join(ev, 'per_image.csv'))
        per_pat[run] = patient_dice(per)
        a, b = s['all17'], s.get('sub2', {})
        rows.append(dict(run=run, model=s['model'], init=s['init'],
                         params=tr.get('n_params', EXPECTED_PARAMS[s['model']]),
                         epochs=tr.get('last_epoch', ''), best_epoch=tr.get('best_epoch', s['epoch']),
                         stop=tr.get('stop_reason', 'TDF-002 R2'), hours=tr.get('train_hours', ''),
                         dice_patient=a['A_dice_patient'], dsc=a['B_dsc'], miou=a['B_miou'], ppv=a['B_ppv'],
                         sub2_dice_patient=b.get('A_dice_patient', np.nan), sub2_dsc=b.get('B_dsc', np.nan),
                         n_images=a['A_n_images'], n_patients=a['A_n_patients']))
    if not rows:
        print(f'STOP: no evaluated run for split {args.split}')
        return 1
    df = pd.DataFrame(rows)
    for c in ('diff_vs_U1', 'ci_low', 'ci_high'):
        df[c] = np.nan
    df['patients_better'] = pd.Series([''] * len(df), dtype=object)
    if REFERENCE in per_pat:
        ref = per_pat[REFERENCE]
        for i, r in df.iterrows():
            if r.run == REFERENCE:
                continue
            cur = per_pat[r.run].reindex(ref.index)
            m, lo, hi = bootstrap_diff(cur.values, ref.values)
            df.loc[i, ['diff_vs_U1', 'ci_low', 'ci_high']] = [m, lo, hi]
            df.loc[i, 'patients_better'] = f'{int((cur.values > ref.values).sum())}/{len(ref)}'
    os.makedirs(args.out_dir, exist_ok=True)
    df.to_csv(os.path.join(args.out_dir, f'compare_{args.split}.csv'), index=False)

    def f(v, nd=4):
        return '' if (v is None or (isinstance(v, float) and np.isnan(v))) else (f'{v:.{nd}f}' if isinstance(v, float) else str(v))
    L = [f'# TDF-004 comparison on {args.split.upper()} ({df.n_patients.iloc[0]} patients, '
         f'{df.n_images.iloc[0]} images, 17 sequences)', '',
         '| Run | Model | Init | Params | Epochs (best) | Stop | Hours | Patient Dice | DSC | mIoU | PPV | '
         'SUB2 patient Dice | SUB2 DSC | Diff vs U1 [95% CI] | Patients better |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in df.itertuples():
        diff = '' if np.isnan(r.diff_vs_U1) else f'{r.diff_vs_U1:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}]'
        L.append(f'| {r.run} | {r.model} | {r.init} | {r.params:,} | {r.epochs} ({r.best_epoch}) | {r.stop} | '
                 f'{f(r.hours, 2) if r.hours != "" else ""} | {f(r.dice_patient)} | {f(r.dsc)} | {f(r.miou)} | '
                 f'{f(r.ppv)} | {f(r.sub2_dice_patient)} | {f(r.sub2_dsc)} | {diff} | {r.patients_better} |')
    L += ['', 'Patient Dice = mean over patients of the mean per-image Dice at 369 (primary). DSC / mIoU / PPV '
          '= paper-style at 224 (mIoU includes background). One seed per model: differences are descriptive.']
    if missing:
        L += ['', f'Not evaluated on {args.split}: {", ".join(missing)}']
    text = '\n'.join(L) + '\n'
    with open(os.path.join(args.out_dir, f'compare_{args.split}.md'), 'w', encoding='utf-8') as fh:
        fh.write(text)
    print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
```

### 8.19 `run_all.bat`

```bat
@echo off
REM TDF-004 milestones M2 + M3 + M4 in ONE window, no user action needed:
REM   M2  train T1, U1, T2, T5, T3, T4 (in this order) and evaluate each on VALIDATION
REM   M3  evaluate E0 (TDF-002 R2) on validation; comparison table outputs\compare_val.md
REM   M4  ONLY if every training run finished: build the test cache, evaluate E0 and all six runs
REM       ONCE on the test set, comparison table outputs\compare_test.md
REM The test key below is released by Claude in the TDF-004 handoff for this block only.
REM Start it in its own window:   start "tdf004" cmd /k run_all.bat
REM After a power cut / sleep / closed window: run it again the same way. Finished runs are
REM skipped, an interrupted run continues from its last finished epoch, and a test result that
REM already exists is never recomputed.
REM Progress: outputs\runs\<run>\log.csv (one row per epoch). Full console text: outputs\runs\tdf004_console.txt

cd /d D:\Rice_Sci\code\seg2d_tdf004
set PY=D:\Miniconda3\envs\transparent-unet\python.exe
set PYTHONPATH=D:\Rice_Sci\code\seg2d_tdf004
set LOG=outputs\runs\tdf004_console.txt
if not exist outputs\runs mkdir outputs\runs
set FAILED=

echo ==== started %date% %time% >> %LOG%
echo TDF-004 is running (about 10-17 hours). Do not close this window.
for %%R in (T1 U1 T2 T5 T3 T4) do call :run %%R

echo Evaluating E0 on validation ...
"%PY%" evaluate.py --run E0 --split val >> %LOG% 2>&1
if errorlevel 1 set FAILED=%FAILED% E0_val
"%PY%" compare.py --split val >> %LOG% 2>&1

if defined FAILED goto :notest

echo ==== M4 test started %date% %time% >> %LOG%
echo All runs finished. M4: building the test cache and testing every model once ...
"%PY%" build_cache.py --split test --test-key I-AM-AT-M4 >> %LOG% 2>&1
if errorlevel 1 goto :error
for %%R in (E0 U1 T1 T2 T5 T3 T4) do call :test %%R
if defined FAILED goto :error
"%PY%" compare.py --split test >> %LOG% 2>&1
if errorlevel 1 goto :error
echo ==== finished %date% %time% >> %LOG%
echo FINISHED. Send outputs\compare_val.md, outputs\compare_test.md and outputs\runs\tdf004_console.txt to Claude.
exit /b 0

:run
echo Training %1 ... progress: outputs\runs\%1\log.csv
"%PY%" train.py --run %1 >> %LOG% 2>&1
set RC=%errorlevel%
if %RC%==0 goto :runeval
if %RC%==2 goto :runeval
echo ==== %1 FAILED with exit code %RC% %date% %time% >> %LOG%
echo %1 FAILED - continuing with the next run
set FAILED=%FAILED% %1
exit /b 0
:runeval
"%PY%" evaluate.py --run %1 --split val >> %LOG% 2>&1
if errorlevel 1 set FAILED=%FAILED% %1_val
exit /b 0

:test
"%PY%" evaluate.py --run %1 --split test --test-key I-AM-AT-M4 >> %LOG% 2>&1
if errorlevel 1 set FAILED=%FAILED% %1_test
exit /b 0

:notest
echo ==== NOT TESTED: failed:%FAILED% %date% %time% >> %LOG%
echo Some runs failed:%FAILED%. The test set was NOT used. Send outputs\runs\tdf004_console.txt to Claude.
exit /b 1

:error
echo ==== STOPPED WITH AN ERROR:%FAILED% %date% %time% >> %LOG%
echo STOPPED WITH AN ERROR - do not restart; send outputs\runs\tdf004_console.txt to Claude
exit /b 1
```

### 8.20 `tests\__init__.py`

(empty file)

### 8.21 `tests\make_fake.py`

```python
"""Fake copy of the BreastDM seg release + split + TDF-001-style index.csv, for the TDF-004 smoke test.

Under --out:
  seg/{train,val,test}/{images,labels}/<pid>/<seq>/p-NNN.{jpg,png}   (369 x 369)
  patient_split.csv, index.csv
7 patients x 2 slices x 17 sequences (train 3, val 2, test 2).
One cross-sequence duplicate in train (Ma-9002 slice 21: SUB6 := SUB5) -> 2 rows excluded=True.
The test patient BreaDM-Be-2102 has slices 20 and 29, and its slice 29 VIBRANT+C5 is a byte copy of
VIBRANT+C4 (as in the real test set), so build_cache.py drops 2 test images (68 -> 66).
Each image: dark noise + a bright disc; the mask is that disc (radius changes with the sequence).
"""
import argparse
import os
import shutil

import numpy as np
import pandas as pd
from PIL import Image

from s4lib.common import ORIG_SIZE, SEQUENCES

PATIENTS = [('BreaDM-Be-9001', 'train'), ('BreaDM-Ma-9002', 'train'), ('BreaDM-Ma-9003', 'train'),
            ('BreaDM-Be-9004', 'val'), ('BreaDM-Ma-9005', 'val'),
            ('BreaDM-Ma-9006', 'test'), ('BreaDM-Be-2102', 'test')]


def slices_of(pid):
    return (20, 29) if pid == 'BreaDM-Be-2102' else (20, 21)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    out = p.parse_args(argv).out
    root = os.path.join(out, 'seg')
    if os.path.isdir(root):
        shutil.rmtree(root)
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:ORIG_SIZE, :ORIG_SIZE]
    rows = []
    for pid, split in PATIENTS:
        for sl in slices_of(pid):
            cy, cx = rng.integers(90, 280), rng.integers(90, 280)
            for k, seq in enumerate(SEQUENCES):
                r = 16 + k % 4
                disc = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
                img = rng.integers(0, 50, size=(ORIG_SIZE, ORIG_SIZE)).astype(np.uint8)
                img[disc] = 200
                ip = os.path.join(root, split, 'images', pid, seq, f'p-{sl:03d}.jpg')
                mp = os.path.join(root, split, 'labels', pid, seq, f'p-{sl:03d}.png')
                os.makedirs(os.path.dirname(ip), exist_ok=True)
                os.makedirs(os.path.dirname(mp), exist_ok=True)
                Image.fromarray(img).save(ip, quality=95)
                Image.fromarray(disc.astype(np.uint8) * 255).save(mp)
                rows.append(dict(pid=pid, cls=pid.split('-')[1], split=split, release=split,
                                 sequence=seq, slice=sl, stem=f'p-{sl:03d}', img_path=ip,
                                 mask_path=mp, excluded=False, reason=''))
    d = os.path.join(root, 'train', 'images', 'BreaDM-Ma-9002')
    shutil.copyfile(os.path.join(d, 'SUB5', 'p-021.jpg'), os.path.join(d, 'SUB6', 'p-021.jpg'))
    d = os.path.join(root, 'test', 'images', 'BreaDM-Be-2102')
    shutil.copyfile(os.path.join(d, 'VIBRANT+C4', 'p-029.jpg'), os.path.join(d, 'VIBRANT+C5', 'p-029.jpg'))
    df = pd.DataFrame(rows)
    sel = (df.pid == 'BreaDM-Ma-9002') & (df.slice == 21) & df.sequence.isin(['SUB5', 'SUB6'])
    df.loc[sel, 'excluded'] = True
    df.loc[sel, 'reason'] = 'identical_to_other_sequence'
    df.to_csv(os.path.join(out, 'index.csv'), index=False)
    pd.DataFrame(PATIENTS, columns=['patient_id', 'split']).to_csv(
        os.path.join(out, 'patient_split.csv'), index=False)
    print('fake data written to', out)


if __name__ == '__main__':
    main()
```

### 8.22 `tests\test_tdf004.py`

```python
"""Unit tests for TDF-004 (no real data, no real weight files needed). Plain asserts, no pytest.

  python -m tests.test_tdf004
Prints PASS/FAIL per test; exit code 1 if any test fails.
"""
import math
import os
import sys
import tempfile
import traceback

import numpy as np
import pandas as pd
import torch

from s4lib.common import NET_SIZE, ORIG_SIZE, TEST_EXCLUDE, TEST_KEY, assert_split_open
from s4lib.data import augment_pair, resize_mask
from s4lib.engine import late_stop, make_optimizer, make_scheduler, warmup_poly_lambda
from s4lib.losses import BCEDiceLoss
from s4lib.metrics import confusion_counts, paper_style, scores_from_counts, summarise
from s4lib.models import EXPECTED_PARAMS, MODELS, build_model, count_parameters
from s4lib.models.deeplab import make_resnet50_dilated
from s4lib.models.swin_unet import SwinTransformerSys, SwinUnet, rearrange_expand
from s4lib import pretrained as P

RESULTS = []


def check(name):
    def deco(fn):
        def run():
            try:
                fn()
                RESULTS.append((name, True, ''))
            except Exception as e:  # noqa: BLE001
                RESULTS.append((name, False, f'{type(e).__name__}: {e}'))
                traceback.print_exc()
        return run
    return deco


def disc(size, cy, cx, r):
    yy, xx = np.mgrid[:size, :size]
    return ((yy - cy) ** 2 + (xx - cx) ** 2 <= r * r).astype(np.uint8)


@check('models: 1x224 -> 1x224 logits, expected parameter counts, finite gradients')
def t_models():
    for name in MODELS:
        torch.manual_seed(0)
        m, rep = build_model(name, 'scratch')
        assert count_parameters(m) == EXPECTED_PARAMS[name], (name, count_parameters(m))
        m.train()
        y = m(torch.randn(2, 1, NET_SIZE, NET_SIZE))
        assert y.shape == (2, 1, NET_SIZE, NET_SIZE), (name, y.shape)
        y.mean().backward()
        g = [p.grad for p in m.parameters() if p.grad is not None]
        assert g and all(torch.isfinite(t).all() for t in g), name
        assert sum(t.abs().sum().item() for t in g) > 0, name


@check('U-Net keeps the TDF-002 parameter names (E0 checkpoint loads)')
def t_unet_names():
    m, _ = build_model('unet')
    keys = set(m.state_dict())
    for k in ('in_conv.0.weight', 'down4.1.3.weight', 'up1.conv.0.weight', 'out_conv.0.weight', 'out_conv.0.bias'):
        assert k in keys, k


@check('Swin-Unet: rearrange = einops b h w (p1 p2 c) -> b (h p1) (w p2) c')
def t_rearrange():
    B, H, W, p, c = 1, 2, 3, 2, 5
    x = torch.arange(B * H * W * p * p * c, dtype=torch.float32).view(B, H, W, p * p * c)
    y = rearrange_expand(x, p)
    assert y.shape == (B, H * p, W * p, c)
    for h in range(H):
        for w in range(W):
            for p1 in range(p):
                for p2 in range(p):
                    want = x[0, h, w, (p1 * p + p2) * c:(p1 * p + p2 + 1) * c]
                    assert torch.equal(y[0, h * p + p1, w * p + p2], want)


@check('Swin-T loading rule: counts on a synthetic Swin-T checkpoint, decoder mirrors encoder')
def t_swin_load():
    torch.manual_seed(0)
    enc = SwinTransformerSys(depths=(2, 2, 6, 2))           # Swin-T encoder shapes
    skip = ('layers_up.', 'concat_back_dim.', 'norm_up.', 'up.', 'output.')
    sd = {k: v for k, v in enc.state_dict().items() if not k.startswith(skip)}
    sd['head.weight'] = torch.randn(1000, 768)
    sd['head.bias'] = torch.randn(1000)
    assert len(sd) == 190, len(sd)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, P.SWIN_FILE)
        torch.save({'model': sd}, path)
        model = SwinUnet()
        rep = P.load_swin_imagenet(model.swin_unet, path)
    assert P.check_report(rep, P.EXPECTED_SWIN) == [], P.check_report(rep, P.EXPECTED_SWIN)
    s = model.swin_unet.state_dict()
    assert torch.equal(s['layers.2.blocks.1.attn.qkv.weight'], sd['layers.2.blocks.1.attn.qkv.weight'])
    assert torch.equal(s['layers_up.1.blocks.0.attn.qkv.weight'], sd['layers.2.blocks.0.attn.qkv.weight'])
    assert torch.equal(s['layers_up.3.blocks.1.mlp.fc2.weight'], sd['layers.0.blocks.1.mlp.fc2.weight'])
    assert torch.equal(s['patch_embed.proj.weight'], sd['patch_embed.proj.weight'])


@check('ResNet-50 loading (A1): old-format file without BN counters, strict into the dilated backbone')
def t_resnet_load():
    import torchvision
    torch.manual_seed(0)
    full = torchvision.models.resnet50(weights=None).state_dict()
    # like the real torchvision file: a plain dict of 267 tensors, no num_batches_tracked, no metadata
    src = {k: v for k, v in full.items() if not k.endswith('num_batches_tracked')}
    assert len(full) == 320 and len(src) == 267
    with tempfile.TemporaryDirectory() as d:
        torch.save(src, os.path.join(d, P.RESNET_FILE))
        r = make_resnet50_dilated()
        rep = P.load_resnet50_imagenet(r, os.path.join(d, P.RESNET_FILE))
        assert P.check_report(rep, P.EXPECTED_RESNET) == [], rep
        counters = {int(m.num_batches_tracked) for m in r.modules() if isinstance(m, torch.nn.BatchNorm2d)}
        assert counters == {0}, counters
        m, rep2 = build_model('deeplabv3', 'imagenet', weights_dir=d)
    w = m.net.backbone.layer4[2].conv3.weight
    assert torch.equal(w, src['layer4.2.conv3.weight'])
    assert torch.equal(m.net.backbone.bn1.running_var, src['bn1.running_var'])
    assert rep2['n_loaded'] == 265 and rep2['n_bn_counters_not_in_file'] == 53


@check('build_model: ImageNet only for deeplabv3 / swin_unet')
def t_registry():
    for name in ('unet', 'unext'):
        try:
            build_model(name, 'imagenet')
        except ValueError:
            continue
        raise AssertionError(f'{name} accepted init=imagenet')


@check('schedule: warm-up 1 epoch, poly to 0 at epoch 40; SGD 0.01 m 0.9 wd 1e-4')
def t_sched():
    steps, epochs = 10, 40
    f = warmup_poly_lambda(steps, epochs)
    assert abs(f(0) - 1e-3) < 1e-12 and abs(f(steps) - 1.0) < 1e-12
    assert f(epochs * steps) == 0.0
    vals = [f(x) for x in range(steps, epochs * steps + 1)]
    assert all(a >= b for a, b in zip(vals, vals[1:]))
    assert 0.31 < f(29 * steps) < 0.33        # start of epoch 30: 32 % of the start LR
    assert 0.28 < f(30 * steps) < 0.30        # end of epoch 30: 29 %
    m = torch.nn.Linear(2, 1)
    o = make_optimizer(m)
    assert isinstance(o, torch.optim.SGD)
    g = o.param_groups[0]
    assert (g['lr'], g['momentum'], g['weight_decay']) == (0.01, 0.9, 1e-4)
    s = make_scheduler(o, steps, epochs)
    assert abs(o.param_groups[0]['lr'] - 1e-5) < 1e-12
    for _ in range(steps):
        o.step(); s.step()
    assert abs(o.param_groups[0]['lr'] - 0.01) < 1e-12


@check('late early stopping: never before 30; then stop when 5 epochs without a new best')
def t_late_stop():
    assert not late_stop(29, 1)
    assert late_stop(30, 22) and late_stop(30, 25)
    assert not late_stop(30, 26) and not late_stop(31, 30)
    assert late_stop(38, 33) and not late_stop(37, 33)
    assert not late_stop(40, 40)


@check('loss: values and limits')
def t_loss():
    f = BCEDiceLoss()
    g = torch.zeros(2, 1, 8, 8)
    g[:, :, 2:5, 2:5] = 1
    good = torch.where(g > 0, torch.tensor(20.0), torch.tensor(-20.0))
    assert f(good, g)[0].item() < 0.01
    assert f(-good, g)[0].item() > 10
    tot, bce, dl = f(torch.zeros(1, 1, 2, 2), torch.tensor([[[[1.0, 0.0], [0.0, 0.0]]]]))
    assert abs(bce.item() - math.log(2)) < 1e-6
    assert abs(dl.item() - 0.5) < 1e-6


@check('mask resize 369 -> 224 and augmentation keep image and mask aligned')
def t_data():
    m = disc(ORIG_SIZE, 180, 150, 30)
    r = resize_mask(m, NET_SIZE)
    ratio = r.sum() / (m.sum() * (NET_SIZE / ORIG_SIZE) ** 2)
    assert 0.9 < ratio < 1.1, ratio
    torch.manual_seed(1)
    m = disc(NET_SIZE, 100, 60, 20)
    img = m * 255
    for s in (0.9, 1.0, 1.1, None):
        for fl in (False, True, None):
            a, b = augment_pair(img.copy(), m.copy(), scale=s, flip=fl)
            assert a.shape == (NET_SIZE, NET_SIZE) and b.shape == (NET_SIZE, NET_SIZE)
            assert np.array_equal(a > 127, b > 0), 'image and mask not aligned'


@check('metrics: hand-made cases, patient-macro, paper-style mIoU/PPV')
def t_metrics():
    s = scores_from_counts([10, 0, 5, 0], [0, 0, 5, 3], [0, 10, 0, 0])
    assert np.allclose(s['dice'], [1.0, 0.0, 2 * 5 / 15, 0.0])
    assert np.allclose(s['iou'], [1.0, 0.0, 0.5, 0.0])
    per = pd.DataFrame({'pid': ['A', 'A', 'A', 'B'], 'dice369': [1, 1, 1, 0.0], 'iou369': [1, 1, 1, 0.0],
                        'precision369': [1, 1, 1, 0.0], 'recall369': [1, 1, 1, 0.0]})
    a = summarise(per, '369')
    assert abs(a['dice_image'] - 0.75) < 1e-9 and abs(a['dice_patient'] - 0.5) < 1e-9
    tn = ORIG_SIZE * ORIG_SIZE - 140 - 40 - 43
    b = paper_style(pd.DataFrame({'tp224': [140], 'fp224': [40], 'fn224': [43], 'tn224': [tn],
                                  'dice224': [280 / 363]}))
    assert abs(b['dsc'] - 0.7713) < 1e-3 and abs(b['miou'] - 0.8136) < 1e-3, b
    assert abs(b['ppv'] - 140 / 180) < 1e-9
    p = torch.zeros(1, 1, 10, 10, dtype=torch.bool)
    g = torch.zeros(1, 1, 10, 10, dtype=torch.bool)
    p[..., 0:4, 0:5] = True
    g[..., 2:6, 0:5] = True
    tp, fp, fn, tn = confusion_counts(p, g)
    assert (tp[0], fp[0], fn[0], tn[0]) == (10, 10, 10, 70)


@check('test duplicates: the two TEST_EXCLUDE rows are dropped')
def t_test_exclude():
    import build_cache
    rows = [dict(pid=p, sequence=s, slice=sl, img_path='x') for p, s, sl in TEST_EXCLUDE]
    rows += [dict(pid='BreaDM-Be-2102', sequence='VIBRANT+C4', slice=28, img_path='x'),
             dict(pid='BreaDM-Ma-9999', sequence='SUB2', slice=29, img_path='x')]
    out, n = build_cache.drop_test_duplicates(pd.DataFrame(rows), strict=False)
    assert n == 2 and len(out) == 2 and set(out.slice) == {28, 29}


@check('compare: paired bootstrap difference')
def t_bootstrap():
    import compare
    m, lo, hi = compare.bootstrap_diff([0.8, 0.7, 0.9, 0.6], [0.7, 0.6, 0.8, 0.5])
    assert abs(m - 0.1) < 1e-9 and abs(lo - 0.1) < 1e-9 and abs(hi - 0.1) < 1e-9
    m, lo, hi = compare.bootstrap_diff([1, 0, 1, 0], [0, 1, 0, 1])
    assert m == 0 and lo < 0 < hi


@check('test split is locked without the M4 key')
def t_lock():
    try:
        assert_split_open('test')
    except RuntimeError:
        assert_split_open('test', TEST_KEY)
        return
    raise AssertionError('test was not locked')


def main():
    for t in (t_models, t_unet_names, t_rearrange, t_swin_load, t_resnet_load, t_registry, t_sched,
              t_late_stop, t_loss, t_data, t_metrics, t_test_exclude, t_bootstrap, t_lock):
        t()
    for name, ok, msg in RESULTS:
        print(('PASS ' if ok else 'FAIL ') + name + (f'  -> {msg}' if msg else ''))
    n_fail = sum(not ok for _, ok, _ in RESULTS)
    print(f'{len(RESULTS) - n_fail}/{len(RESULTS)} tests passed')
    return 1 if n_fail else 0


if __name__ == '__main__':
    sys.exit(main())
```

---
End of handoff TDF-004 (M0–M4, with amendments A1 and A2). The test key is released ONLY for the M4 block of run_all.bat and for the fake-data commands of STEP 3.
