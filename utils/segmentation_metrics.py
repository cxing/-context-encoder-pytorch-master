import numpy as np
from typing import Dict, Any

# 整体精度类：Pixel Accuracy
# 平均像素精度类：Mean Pixel Accuracy
# 交并比类：Per-class IoU、Mean IoU
# 同时附带 Dice、Precision、Recall、F1 等常用指标

def _fast_hist(true: np.ndarray, pred: np.ndarray, num_classes: int) -> np.ndarray:
    """快速生成单张图像的混淆矩阵"""
    mask = (true >= 0) & (true < num_classes)
    hist = np.bincount(
        num_classes * true[mask].astype(int) + pred[mask].astype(int),
        minlength=num_classes ** 2,
    ).reshape(num_classes, num_classes)
    return hist

def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """
    计算混淆矩阵
    参数:
        y_true, y_pred: [N,H,W] 或 [H,W] 的整型数组
        num_classes: 类别数
    返回:
        cm: [C,C] 的矩阵，其中 cm[i,j] 表示真实为 i 但预测为 j 的像素数
    """
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape.")
    if y_true.ndim == 3:
        cm = np.zeros((num_classes, num_classes), dtype=np.int64)
        for i in range(y_true.shape[0]):
            cm += _fast_hist(y_true[i].ravel(), y_pred[i].ravel(), num_classes)
        return cm
    else:
        return _fast_hist(y_true.ravel(), y_pred.ravel(), num_classes)

def pixel_accuracy(cm: np.ndarray) -> float:
    """整体像素精度"""
    correct = np.diag(cm).sum()
    total = cm.sum()
    return float(correct) / (float(total) + 1e-12)

def mean_accuracy(cm: np.ndarray) -> float:
    """平均像素精度"""
    with np.errstate(divide="ignore", invalid="ignore"):
        acc = np.diag(cm) / cm.sum(axis=1)
    acc = np.nan_to_num(acc)
    return float(acc.mean())

def per_class_iou(cm: np.ndarray) -> np.ndarray:
    """逐类 IoU"""
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = tp + fp + fn
    iou = np.divide(tp, denom, out=np.zeros_like(tp), where=denom != 0)
    return iou

def mean_iou(cm: np.ndarray) -> float:
    """平均 IoU"""
    return float(per_class_iou(cm).mean())

def per_class_dice(cm: np.ndarray) -> np.ndarray:
    """逐类 Dice 系数"""
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2 * tp + fp + fn
    dice = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom != 0)
    return dice

def mean_dice(cm: np.ndarray) -> float:
    """平均 Dice 系数"""
    return float(per_class_dice(cm).mean())

def per_class_precision(cm: np.ndarray) -> np.ndarray:
    """逐类精确率"""
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    denom = tp + fp
    prec = np.divide(tp, denom, out=np.zeros_like(tp), where=denom != 0)
    return prec

def per_class_recall(cm: np.ndarray) -> np.ndarray:
    """逐类召回率"""
    tp = np.diag(cm).astype(float)
    fn = cm.sum(axis=1) - tp
    denom = tp + fn
    rec = np.divide(tp, denom, out=np.zeros_like(tp), where=denom != 0)
    return rec

def f1_from_pr(prec: np.ndarray, rec: np.ndarray) -> np.ndarray:
    """根据 Precision 与 Recall 计算 F1"""
    denom = prec + rec
    f1 = np.divide(2 * prec * rec, denom, out=np.zeros_like(denom), where=denom != 0)
    return f1

def reduce_metrics(cm: np.ndarray) -> Dict[str, Any]:
    """
    汇总输出常用语义分割指标
    返回:
        包含整体精度、平均精度、mIoU、mDice、Precision、Recall、F1 的字典
    """
    iou_c = per_class_iou(cm)
    dice_c = per_class_dice(cm)
    prec_c = per_class_precision(cm)
    rec_c  = per_class_recall(cm)
    f1_c   = f1_from_pr(prec_c, rec_c)

    out = {
        "pixel_acc": pixel_accuracy(cm),
        "mean_acc":  mean_accuracy(cm),
        "mIoU":      float(iou_c.mean()),
        "mDice":     float(dice_c.mean()),
        "mPrecision": float(prec_c.mean()),
        "mRecall":    float(rec_c.mean()),
        "mF1":        float(f1_c.mean()),
        "per_class": {
            "IoU":   iou_c.tolist(),
            "Dice":  dice_c.tolist(),
            "Prec":  prec_c.tolist(),
            "Recall":rec_c.tolist(),
            "F1":    f1_c.tolist(),
        }
    }
    return out
