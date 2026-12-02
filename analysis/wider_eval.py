"""Python re-implementation of the official WIDER FACE MATLAB evaluation (eval_tools: evaluation.m,
norm_score.m, boxoverlap.m, VOCap.m). Predictions: dict img_relpath ("0--Parade/xxx.jpg") -> array [[x,y,w,h,score],...].
Scores are min-max normalised over the whole detector output (norm_score.m); IoU 0.5; 1000 thresholds."""
import numpy as np, scipy.io as sio

GT = '/root/data/wider/eval/eval_tools/ground_truth'

def boxoverlap(a, b):
    x1 = np.maximum(a[:, 0], b[0]); y1 = np.maximum(a[:, 1], b[1])
    x2 = np.minimum(a[:, 2], b[2]); y2 = np.minimum(a[:, 3], b[3])
    w = x2 - x1 + 1; h = y2 - y1 + 1; inter = w * h
    aa = (a[:, 2] - a[:, 0] + 1) * (a[:, 3] - a[:, 1] + 1); ba = (b[2] - b[0] + 1) * (b[3] - b[1] + 1)
    o = inter / (aa + ba - inter); o[(w <= 0) | (h <= 0)] = 0
    return o

def image_evaluation(pred, gt, ignore, iou=0.5):
    pred = pred.copy(); gt = gt.astype(float).copy()
    pred[:, 2] += pred[:, 0]; pred[:, 3] += pred[:, 1]; gt[:, 2] += gt[:, 0]; gt[:, 3] += gt[:, 1]
    pred_recall = np.zeros(len(pred)); recall = np.zeros(len(gt)); prop = np.ones(len(pred))
    for h in range(len(pred)):
        ov = boxoverlap(gt, pred[h, :4]); idx = int(np.argmax(ov))
        if ov[idx] >= iou:
            if ignore[idx] == 0: recall[idx] = -1; prop[h] = -1
            elif recall[idx] == 0: recall[idx] = 1
        pred_recall[h] = (recall == 1).sum()
    return pred_recall, prop

def image_pr_info(T, pred, prop, pred_recall):
    # scores sorted descending: last index with score >= th is (number of scores >= th) - 1
    th = 1 - np.arange(1, T + 1) / T
    n = np.searchsorted(-pred[:, 4], -th, side='right')
    cp = np.r_[0, np.cumsum(prop == 1)]
    info = np.zeros((T, 2)); ok = n > 0
    info[ok, 0] = cp[n[ok]]; info[ok, 1] = pred_recall[n[ok] - 1]
    return info

def voc_ap(rec, prec):
    mrec = np.r_[0, rec, 1]; mpre = np.r_[0, prec, 0]
    for i in range(len(mpre) - 2, -1, -1): mpre[i] = max(mpre[i], mpre[i + 1])
    i = np.where(mrec[1:] != mrec[:-1])[0] + 1
    return float(np.sum((mrec[i] - mrec[i - 1]) * mpre[i]))

def evaluate(preds, T=1000):
    allsc = np.concatenate([p[:, 4] for p in preds.values() if len(p)])
    lo, hi = allsc.min(), allsc.max()
    norm = {k: (np.c_[p[:, :4], (p[:, 4] - lo) / (hi - lo)] if len(p) else p) for k, p in preds.items()}
    norm = {k: p[np.argsort(-p[:, 4], kind='stable')] if len(p) else p for k, p in norm.items()}
    out = {}
    for setting in ['easy', 'medium', 'hard']:
        m = sio.loadmat(f'{GT}/wider_{setting}_val.mat')
        curve = np.zeros((T, 2)); count = 0
        for i in range(61):
            ev = str(m['event_list'][i, 0][0]); files = m['file_list'][i, 0]; bbx = m['face_bbx_list'][i, 0]; keep = m['gt_list'][i, 0]
            for j in range(len(files)):
                name = f"{ev}/{str(files[j, 0][0])}.jpg"; gt = bbx[j, 0]; k = keep[j, 0].ravel()
                count += len(k)
                p = norm.get(name, np.zeros((0, 5)))
                if len(gt) == 0 or len(p) == 0: continue
                ign = np.zeros(len(gt)); ign[k - 1] = 1
                pr, prop = image_evaluation(p, gt, ign)
                curve += image_pr_info(T, p, prop, pr)
        with np.errstate(invalid='ignore', divide='ignore'):
            prec = curve[:, 1] / curve[:, 0]; rec = curve[:, 1] / count
        out[setting] = voc_ap(rec, np.nan_to_num(prec))
    return out
