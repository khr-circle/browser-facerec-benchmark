# browser-facerec-benchmark

Code, browser pages and aggregate results for the paper:

> Robin, K. H. (2026). *Browser-Based Face Recognition on Low-Cost Phones: Accuracy, Robustness and Reviewer Load in Open-Set Screening*. Manuscript submitted for publication.

The study asks whether face detection and matching can run entirely in the web browser of a low-cost phone, so that photographs stay on the device and every candidate match is checked by a person. It compares in-browser pipelines built from face-api.js (C1) and a MobileFaceNet-style network run in TensorFlow.js (C2) with a ResNet-50 server reference, using public benchmarks, synthetic image degradations, crowd-photo bystander faces and measurements on four phones. Crowdsourced missing-person search is the motivating use case.

**This repository contains no face images, face descriptors, dataset files or model weights.** Obtain the datasets and models from their providers (see *Third-party terms*).

## Contents

| Folder | What it holds |
| --- | --- |
| `analysis/` | Python analysis: verification metrics and statistical tests (`metrics.py`), E1/E5/E6 analysis (`e1_analysis.py`), WIDER FACE evaluation re-implemented from the official MATLAB tools (`wider_eval.py`, `e2_faceapi.py`), MediaPipe BlazeFace decoder (`blazeface.py`), E3 degradation generator and analysis (`e3_make.py`, `e3_analysis.py`), E4 open-set analysis (`e4_analysis.py`), alignment and reference descriptors with OpenCV (`embed_cv.py`, `emb_worker.sh`), ONNX-to-TensorFlow.js graph converter (`onnx2tfjs.py`) and figure script (`figures.py`) |
| `browser/` | Runner page used to extract face-api.js detections, landmarks and descriptors for E1–E4 (`runner_index.html`), the TensorFlow.js interpreter for the MobileFaceNet-style network (`mbf.js`), and the phone benchmark page for E7 (`phone_benchmark.html`) |
| `results/` | Aggregate results: E1/E5/E6 (`e1_results.json`), E2 (`e2_all.json`), E3 (`e3_results*.json`, `e3_manifest.json` with the seeded degradation list), E4 (`e4_results*.json`), E7 phone runs (`phones/`), and run metadata (`meta.jsonl`) |
| `figures/` | Figures 2–4 of the paper (PNG, 300 dpi) |

## Experiments

| ID | Question | Main script or page |
| --- | --- | --- |
| E1 | Verification on LFW, CALFW, CPLFW (10-fold) | `browser/runner_index.html`, `analysis/embed_cv.py`, `analysis/e1_analysis.py` |
| E2 | Face detectors on WIDER FACE validation | `browser/runner_index.html`, `analysis/e2_faceapi.py`, `analysis/blazeface.py` |
| E3 | Robustness to 30 seeded degradations | `analysis/e3_make.py`, `analysis/e3_analysis.py` |
| E4 | Open-set 1:N search, galleries of 100–8,157 | `analysis/e4_analysis.py` |
| E5, E6 | Model comparison and threshold selection | `analysis/e1_analysis.py` |
| E7 | Model download, start-up and per-face latency on phones | `browser/phone_benchmark.html` |

## Requirements

- Python 3.10 or later with NumPy, SciPy, OpenCV 5.0 (with the DNN module) and Matplotlib
- A Chromium-based browser (Chrome or Edge) for the runner page; any current mobile browser for the phone benchmark
- @vladmandic/face-api 1.7.15 and TensorFlow.js 4.22 (the phone page loads face-api.js from jsDelivr)

## Reproducing the results

1. Download the datasets (below) and the InsightFace `buffalo_s` and `buffalo_l` model packs.
2. Run `browser/runner_index.html` locally with the face-api.js models next to it, choose the dataset folder, and run the tasks. It writes one JSON-lines file per task.
3. Compute the C2 and ResNet-50 descriptors from those files with `analysis/embed_cv.py`, then run the analysis scripts.
4. For E7, host `browser/phone_benchmark.html` with the face-api.js weights in `model/` and the converted MobileFaceNet graph (from `analysis/onnx2tfjs.py`) in `mbf/`, and open it on each phone.

The scripts keep the file paths of the original environment as constants near the top of each file; change them to your own folders.

## Data sources

- LFW (Huang et al., 2007), deep-funneled release
- CALFW (Zheng, Deng & Hu, 2017) and CPLFW (Zheng & Deng, 2018)
- WIDER FACE validation set and evaluation tools (Yang et al., 2016)

## Licence

- **Code** (`analysis/`, `browser/`): MIT. See [LICENSE](LICENSE).
- **Results and figures** (`results/`, `figures/`): [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

## Third-party terms

These licences cover only the author's own code, results and figures. Third-party material keeps its own terms:

- **Datasets.** LFW, CALFW and CPLFW are distributed without an explicit licence and contain third-party photographs; use them for non-commercial academic benchmarking only. WIDER FACE is distributed under CC BY-NC-ND. No images, or images derived from them, are included here; obtain the datasets from their providers.
- **InsightFace models** (`buffalo_s`, `buffalo_l`): the pretrained models are licensed for non-commercial research only (InsightFace code is MIT). They are not included; obtain them from InsightFace.
- **face-api.js** (justadudewhohacks; @vladmandic/face-api): MIT, including its model weights, which are loaded from the original sources rather than redistributed.
- **MediaPipe BlazeFace** (Google): Apache-2.0; the model file is not included.
- **TensorFlow.js** (Google): Apache-2.0.

## Ethics

The study used only public benchmark datasets and synthetic inputs, recruited no participants and collected no new images of people. It was approved by the Research Ethics Committee of World University of Bangladesh (WUB/REC/2026-02-000026). The phone benchmark processes computer-generated noise images only.

## Citation

Please cite the paper above and this repository. A `CITATION.cff` file is included; the archived release DOI will be added after deposit on Zenodo.

## Contact

Kazi Hassan Robin, Department of Computer Science and Engineering, World University of Bangladesh. robin1@cse.wub.edu.bd
