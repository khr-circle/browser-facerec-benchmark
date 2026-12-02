"""MediaPipe BlazeFace short-range (blaze_face_short_range.tflite) run with OpenCV DNN (classic engine, NCHW),
re-implementing MediaPipe's face_detection_short_range graph: aspect-preserving letterbox to 128x128, input in [-1,1],
SSD anchors (strides 8,16,16,16; 2 anchors/cell on 16x16, 6 on 8x8; fixed size), box/keypoint decoding with scale 128,
sigmoid score (clipped at +-100), weighted NMS at IoU 0.3.
usage: python3 blazeface.py <imagelist> <out.jsonl> <dataroot> [min_score=0.05]"""
import sys, json, numpy as np, cv2

def anchors():
    a = []
    for stride, n in [(8, 2), (16, 6)]:
        g = 128 // stride
        for y in range(g):
            for x in range(g):
                for _ in range(n): a.append([(x + 0.5) / g, (y + 0.5) / g])
    return np.array(a, np.float32)
ANC = anchors(); assert len(ANC) == 896

NET = cv2.dnn.readNetFromTFLite('/root/work/models/mediapipe/blaze_face_short_range.tflite', engine=cv2.dnn.ENGINE_CLASSIC)

def iou(b, bs):
    x1 = np.maximum(b[0], bs[:, 0]); y1 = np.maximum(b[1], bs[:, 1]); x2 = np.minimum(b[2], bs[:, 2]); y2 = np.minimum(b[3], bs[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / ((b[2] - b[0]) * (b[3] - b[1]) + (bs[:, 2] - bs[:, 0]) * (bs[:, 3] - bs[:, 1]) - inter + 1e-12)

def weighted_nms(boxes, kps, scores, thr=0.3):
    order = np.argsort(-scores); out = []
    while len(order):
        top = order[0]; ov = iou(boxes[top], boxes[order]); grp = order[ov > thr]
        w = scores[grp][:, None]
        out.append((float(scores[top]), (boxes[grp] * w).sum(0) / w.sum(), (kps[grp] * w[:, :, None]).sum(0) / w.sum()))
        order = order[ov <= thr]
    return out

def detect(img_bgr, min_score=0.05):
    h, w = img_bgr.shape[:2]; s = 128 / max(h, w); nh, nw = round(h * s), round(w * s)
    px, py = (128 - nw) // 2, (128 - nh) // 2
    canvas = np.zeros((128, 128, 3), np.uint8); canvas[py:py + nh, px:px + nw] = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    x = (cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None]
    NET.setInput(x); cls, reg = NET.forward(['classificators', 'regressors'])
    sc = 1 / (1 + np.exp(-np.clip(cls[0, :, 0], -100, 100))); r = reg[0]
    keep = sc >= min_score
    if not keep.any(): return []
    r, sc, A = r[keep], sc[keep], ANC[keep]
    cx = r[:, 0] / 128 + A[:, 0]; cy = r[:, 1] / 128 + A[:, 1]; bw = r[:, 2] / 128; bh = r[:, 3] / 128
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
    kps = np.stack([r[:, 4 + 2 * k:6 + 2 * k] / 128 + A for k in range(6)], 1)
    dets = []
    for score, b, k in weighted_nms(boxes, kps, sc):
        # undo letterbox: normalised 128-canvas coords -> original pixels
        bx = (b * 128 - [px, py, px, py]) / s; kk = (k * 128 - [px, py]) / s
        dets.append([round(float(bx[0]), 2), round(float(bx[1]), 2), round(float(bx[2] - bx[0]), 2), round(float(bx[3] - bx[1]), 2), round(score, 4), np.round(kk, 2).tolist()])
    return dets

if __name__ == '__main__':
    lst, outp, root = sys.argv[1:4]; ms = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05
    with open(outp, 'w') as f:
        for img in open(lst).read().split():
            f.write(json.dumps({'img': img, 'blaze': detect(cv2.imread(f'{root}/{img}'), ms)}) + '\n')
