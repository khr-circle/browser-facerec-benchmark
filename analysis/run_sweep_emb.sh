#!/bin/bash
# Embed the unique picked detections of a threshold sweep: C2 (mbf) + ResNet-50 from SSD landmarks, C2 from Tiny landmarks.
cd /home/claude/rerun; n=$1; mkdir -p lab/sweepemb chunks_sweep/$n
for det in ssd tiny; do [ -f chunks_sweep/$n/$det.00.jsonl ] || split -l 1500 -d -a 2 --additional-suffix=.jsonl lab/sweepu_${n}_$det.jsonl chunks_sweep/$n/$det.; done
job() { f=$1; n=$2; b=$(basename $f .jsonl); det=${b%%.*}; out=lab/sweepemb/${n}_$b.npz
  [ -f $out ] && return; if [ $det = ssd ]; then DET=ssd NETS=mbf,r50 OMP_NUM_THREADS=1 python3 -I embed_sweep.py $f $out /home/claude/data; else DET=tiny NETS=mbf OMP_NUM_THREADS=1 python3 -I embed_sweep.py $f $out /home/claude/data; fi; }
export -f job
ls chunks_sweep/$n/*.jsonl | xargs -P 2 -I{} bash -c "job {} $n"
echo EMB_DONE $n
