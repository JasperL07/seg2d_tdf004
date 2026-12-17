# TDF-004 comparison on VAL (19 patients, 1989 images, 17 sequences)

| Run | Model | Init | Params | Epochs (best) | Stop | Hours | Patient Dice | DSC | mIoU | PPV | SUB2 patient Dice | SUB2 DSC | Diff vs U1 [95% CI] | Patients better |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E0 | unet | scratch | 4,317,825 |  (24) | TDF-002 R2 |  | 0.6372 | 0.6551 | 0.7736 | 0.7576 | 0.7109 | 0.7145 | +0.0001 [-0.0492, +0.0526] | 10/19 |
| U1 | unet | scratch | 4,317,825 | 30 (22) | late_stop | 1.00 | 0.6372 | 0.6603 | 0.7874 | 0.7629 | 0.7104 | 0.7057 |  |  |
| T1 | unext | scratch | 253,417 | 30 (17) | late_stop | 0.57 | 0.6017 | 0.6467 | 0.7998 | 0.7666 | 0.6972 | 0.7005 | -0.0355 [-0.1057, +0.0237] | 10/19 |
| T2 | swin_unet | imagenet | 27,168,132 | 30 (18) | late_stop | 1.66 | 0.6716 | 0.7089 | 0.8067 | 0.7562 | 0.7231 | 0.7474 | +0.0344 [-0.0284, +0.0943] | 13/19 |
| T5 | swin_unet | scratch | 27,168,132 | 33 (28) | late_stop | 1.81 | 0.6133 | 0.6514 | 0.7843 | 0.7072 | 0.6736 | 0.7026 | -0.0239 [-0.0749, +0.0220] | 9/19 |
| T3 | deeplabv3 | imagenet | 39,633,729 | 30 (7) | late_stop | 1.94 | 0.5869 | 0.6322 | 0.7742 | 0.6548 | 0.6406 | 0.6675 | -0.0503 [-0.1064, +0.0047] | 5/19 |
| T4 | deeplabv3 | scratch | 39,633,729 | 30 (21) | late_stop | 1.95 | 0.5712 | 0.6140 | 0.7718 | 0.6769 | 0.6113 | 0.6398 | -0.0659 [-0.1242, -0.0124] | 6/19 |

Patient Dice = mean over patients of the mean per-image Dice at 369 (primary). DSC / mIoU / PPV = paper-style at 224 (mIoU includes background). One seed per model: differences are descriptive.
