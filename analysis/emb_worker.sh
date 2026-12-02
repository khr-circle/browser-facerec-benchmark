#!/bin/bash
# usage: emb_worker.sh <worker> <nworkers> ; resumable (skips chunks with an npz)
cd /root/eval/scripts; i=0
for c in ${CHUNKS:-/root/eval/lab/chunks}/*; do
  if [ $((i % $2)) -eq $1 ]; then o=${OUTDIR:-/root/eval/lab/emb}/$(basename $c).npz; [ -f $o ] || OMP_NUM_THREADS=1 python3 embed_cv.py $c $o /root/data; fi; i=$((i+1))
done; echo worker $1 done
