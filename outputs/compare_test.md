# TDF-004 comparison on TEST (47 patients, 6849 images, 17 sequences)

| Run | Model | Init | Params | Epochs (best) | Stop | Hours | Patient Dice | DSC | mIoU | PPV | SUB2 patient Dice | SUB2 DSC | Diff vs U1 [95% CI] | Patients better |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E0 | unet | scratch | 4,317,825 |  (24) | TDF-002 R2 |  | 0.7237 | 0.7542 | 0.8309 | 0.8542 | 0.8129 | 0.8494 | -0.0099 [-0.0289, +0.0105] | 21/47 |
| U1 | unet | scratch | 4,317,825 | 30 (22) | late_stop | 1.00 | 0.7336 | 0.7619 | 0.8251 | 0.8405 | 0.8063 | 0.8483 |  |  |
| T1 | unext | scratch | 253,417 | 30 (17) | late_stop | 0.57 | 0.7184 | 0.7615 | 0.8339 | 0.8170 | 0.7960 | 0.8304 | -0.0152 [-0.0532, +0.0236] | 17/47 |
| T2 | swin_unet | imagenet | 27,168,132 | 30 (18) | late_stop | 1.66 | 0.7709 | 0.8068 | 0.8526 | 0.8499 | 0.8670 | 0.8822 | +0.0373 [+0.0016, +0.0727] | 28/47 |
| T5 | swin_unet | scratch | 27,168,132 | 33 (28) | late_stop | 1.81 | 0.7214 | 0.7585 | 0.8143 | 0.7869 | 0.7956 | 0.8353 | -0.0121 [-0.0561, +0.0273] | 20/47 |
| T3 | deeplabv3 | imagenet | 39,633,729 | 30 (7) | late_stop | 1.94 | 0.7201 | 0.7386 | 0.8180 | 0.7699 | 0.7886 | 0.8054 | -0.0135 [-0.0509, +0.0225] | 15/47 |
| T4 | deeplabv3 | scratch | 39,633,729 | 30 (21) | late_stop | 1.95 | 0.7162 | 0.7431 | 0.8200 | 0.7915 | 0.7968 | 0.8111 | -0.0174 [-0.0522, +0.0182] | 16/47 |

Patient Dice = mean over patients of the mean per-image Dice at 369 (primary). DSC / mIoU / PPV = paper-style at 224 (mIoU includes background). One seed per model: differences are descriptive.
