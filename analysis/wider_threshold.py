"""Detections per WIDER FACE validation image and the share not matching any annotated face, by detection threshold
(from the E2 detections kept at score > 0.05). Match: IoU >= 0.5 with an annotated face, or (because face-api.js boxes are
wider than WIDER annotations) the annotation's centre inside the box with the annotation at least 0.4x the box width."""
import json, numpy as np
gt='/home/claude/data/wider_meta/wider_face_split/wider_face_val_bbx_gt.txt'
L=open(gt).read().split('\n'); i=0; G={}
while i < len(L) and L[i].strip():
    name=L[i].strip(); n=int(L[i+1]); faces=[list(map(int,L[i+2+j].split()[:4])) for j in range(max(n,1))]
    G[name]=np.array(faces if n else np.zeros((0,4)),float); i+=2+max(n,1)
def match(d, B):
    if not len(B): return False
    x1=np.maximum(d[0],B[:,0]); y1=np.maximum(d[1],B[:,1]); x2=np.minimum(d[0]+d[2],B[:,0]+B[:,2]); y2=np.minimum(d[1]+d[3],B[:,1]+B[:,3])
    inter=np.clip(x2-x1,0,None)*np.clip(y2-y1,0,None); ov=inter/(d[2]*d[3]+B[:,2]*B[:,3]-inter)
    if ov.max() >= 0.5: return True
    cx=B[:,0]+B[:,2]/2; cy=B[:,1]+B[:,3]/2
    return bool(((cx>d[0])&(cx<d[0]+d[2])&(cy>d[1])&(cy<d[1]+d[3])&(B[:,2]>0.4*d[2])).any())
F='/mnt/user-data/attachments/ec0fe3dd-1f78-5b47-b981-c63283aaf247/f267123e-det_wider.jsonl'
rows=[json.loads(l) for l in open(F)]; R={}
for det in ['ssd','tiny416']:
    R[det]={}
    for t in [0.5,0.4,0.3,0.2,0.1]:
        tot=tp=0
        for r in rows:
            B=G[r['img'].split('images/')[1]]
            for d in r[det]:
                if d[4] > t: tot+=1; tp+=match(d,B)
        R[det][str(t)]=dict(per_image=tot/len(rows), unmatched_per_image=(tot-tp)/len(rows), unmatched_share=(tot-tp)/tot)
        print(det, t, {k: round(v,3) for k,v in R[det][str(t)].items()})
json.dump(R, open('/home/claude/rerun/lab/wider_threshold.json','w'), indent=1)
