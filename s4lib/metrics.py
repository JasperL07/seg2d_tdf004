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
def confusion_counts(pred, gt):  # 逐图统计前景和背景各预测对了多少、错了多少
    """pred, gt: bool tensors B x H x W (or B x 1 x H x W). Returns int64 numpy TP, FP, FN, TN (B,)."""
    dims = tuple(range(1, pred.dim()))
    tp = (pred & gt).sum(dims)  # 预测前景，实际也是前景
    fp = (pred & ~gt).sum(dims)  # 多圈出的前景
    fn = (~pred & gt).sum(dims)  # 漏掉的前景
    tn = (~pred & ~gt).sum(dims)  # 正确识别的背景
    return [t.long().cpu().numpy() for t in (tp, fp, fn, tn)]


def scores_from_counts(tp, fp, fn):  # 把每张图的像素计数换算为 Dice、IoU、Precision 和 Recall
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


def summarise(per, suffix=''):  # 同时计算每张图等权和每位患者等权的平均分
    """per: DataFrame with pid and score columns named <score><suffix>. Image- and patient-macro."""
    out = {}
    for c in SCORE_COLS:
        col = c + suffix
        out[f'{c}_image'] = float(per[col].mean())
        out[f'{c}_patient'] = float(per.groupby('pid')[col].mean().mean())  # 先对同一患者的图平均，再对患者平均
    out['n_images'] = int(len(per))
    out['n_patients'] = int(per.pid.nunique())
    return out


def paper_style(per):  # 计算 224×224 上的论文口径 DSC、mIoU 和 PPV
    """per: DataFrame with per-image 224 counts tp224, fp224, fn224, tn224 and dice224."""
    tp, fp, fn, tn = (float(per[c].sum()) for c in ('tp224', 'fp224', 'fn224', 'tn224'))
    iou_t = tp / (tp + fp + fn) if tp + fp + fn > 0 else 1.0
    iou_b = tn / (tn + fn + fp) if tn + fn + fp > 0 else 1.0
    return dict(dsc=float(per.dice224.mean()), miou=(iou_t + iou_b) / 2.0,
                iou_tumour_pooled=iou_t, iou_background_pooled=iou_b,
                ppv=tp / (tp + fp) if tp + fp > 0 else 0.0)


def full_summary(per):  # 给 369 指标加 A_ 前缀，给 224 指标加 B_ 前缀，并合并返回
    """A (369) and B (224) summaries, keys prefixed 'A_' / 'B_'."""
    out = {f'A_{k}': v for k, v in summarise(per, '369').items()}
    out.update({f'B_{k}': v for k, v in paper_style(per).items()})
    return out


def patient_dice(per):  # 返回每位患者各自的 369 Dice 平均值
    """Series pid -> mean Dice (369) over that patient's images."""
    return per.groupby('pid').dice369.mean()
