# FaceVision Evaluation Report

Comprehensive evaluation of **FaceVision** (OpenCV YuNet face detector + SFace face recognizer) on local hardware.

---

## 1. System & Hardware Specifications

- **Device / Host**: Windows PC
- **Operating System**: Microsoft Windows 10 Pro (64-bit, Version 10.0.19045)
- **CPU**: Intel(R) Core(TM) i3-7020U CPU @ 2.30 GHz (2 physical cores, 4 logical threads)
- **RAM**: 7.84 GB (~8 GB usable)
- **Python Runtime**: Python 3.13.2 (64-bit)
- **Key Libraries**:
  - `opencv-contrib-python`: 5.1.0.95
  - `numpy`: 2.5.5
  - `matplotlib`: 3.11.2

---

## 2. Models & Dataset

### 2.1 Models Evaluated
- **Face Detector**: YuNet (`models/face_detection_yunet_2023mar.onnx`, 232 KB)
  - Input resolution: Dynamic (per image shape)
  - Score threshold: 0.90, NMS threshold: 0.30, Top-K: 5000
- **Face Recognizer**: SFace (`models/face_recognition_sface_2021dec.onnx`, 38.6 MB)
  - Feature embedding dimension: 128
  - Metric: Cosine similarity ($\in [-1, 1]$)

### 2.2 Dataset Structure
- **Dataset**: Kaggle *Face Recognition Dataset*
- **Path**: `D:\FaceVision\dataset`
- **Partition selected**: `Original Images` (`dataset/Original Images/Original Images/`)
- **Total identity classes**: 31 persons
- **Total images found**: 2,562 images
- **Class distribution**: Min 30 images (`Kashyap`), Max 120 images (`Brad Pitt`)

---

## 3. Evaluation Protocol

1. **Class Split**: 31 identities split into 25 registered gallery identities and 6 unknown impostor identities.
2. **Enrollment**: Up to 5 images per registered identity are enrolled into the gallery.
3. **Probe Split**: Remaining images for registered subjects are split 50/50 into Validation and Test probes. Impostor images are likewise split 50/50.
4. **Decision Rule**: Probe matches against the gallery using maximum cosine similarity score. Accepted if $\text{score} \ge \tau$.
5. **Threshold Selection**: Threshold $\tau$ is chosen on the Validation set to maximize overall accuracy, then evaluated strictly on the unseen Test set.

---

## 4. Run 1: Default Partition (`--seed 42`)

- **Output Directory**: `eval_output/`
- **Selected Threshold ($\tau$)**: **0.46** (Validation Accuracy: 99.24%)
- **Average Time per Image**: 114.50 ms
- **Throughput**: **8.73 FPS** (Detection + Alignment + Embedding)

### 4.1 Sample & Partition Breakdown
- Total images processed: 2,562
- Images without detected face: 607 (23.69%)
- Registered subjects: 25 | Impostors: 6
- Enrolled gallery embeddings: 96 (out of 125 candidate slots; 29 missed detection)
- Validation probes: 750 known + 171 unknown = 921
- Test probes: 762 known + 176 unknown = 938

### 4.2 Test Set Results (Table 6)
| Threshold $\tau$ | Accuracy (%) | FAR (%) | FRR (%) | Speed (FPS) |
|:---:|:---:|:---:|:---:|:---:|
| 0.300 | 83.16 | 89.77 | 0.00 | 8.7 |
| 0.363 | 92.86 | 38.07 | 0.00 | 8.7 |
| 0.450 | 99.36 | 2.27 | 0.26 | 8.7 |
| **0.460 (selected)** | **99.36** | **2.27** | **0.26** | **8.7** |

### 4.3 Generated Artifacts
- `eval_output/results.json`
- `eval_output/results_table.md`
- `eval_output/fig_far_frr.png`
- `eval_output/fig_similarity_hist.png`

---

## 5. Run 2: Random Partition (`--seed 7`)

- **Output Directory**: `eval_output_seed7/`
- **Selected Threshold ($\tau$)**: **0.44** (Validation Accuracy: 99.24%)
- **Average Time per Image**: 116.23 ms
- **Throughput**: **8.60 FPS** (Detection + Alignment + Embedding)

### 5.1 Sample & Partition Breakdown
- Total images processed: 2,562
- Images without detected face: 607 (23.69%)
- Registered subjects: 25 | Impostors: 6
- Enrolled gallery embeddings: 97 (out of 125 candidate slots; 28 missed detection)
- Validation probes: 751 known + 170 unknown = 921
- Test probes: 765 known + 172 unknown = 937

### 5.2 Test Set Results (Table 6)
| Threshold $\tau$ | Accuracy (%) | FAR (%) | FRR (%) | Speed (FPS) |
|:---:|:---:|:---:|:---:|:---:|
| 0.300 | 86.77 | 66.86 | 1.05 | 8.6 |
| 0.363 | 95.62 | 18.60 | 1.18 | 8.6 |
| **0.440 (selected)** | **98.83** | **1.16** | **1.18** | **8.6** |
| 0.450 | 98.93 | 0.58 | 1.18 | 8.6 |

### 5.3 Generated Artifacts
- `eval_output_seed7/results.json`
- `eval_output_seed7/results_table.md`
- `eval_output_seed7/fig_far_frr.png`
- `eval_output_seed7/fig_similarity_hist.png`

---

## 6. Seed Comparison & Robustness Analysis

| Metric | Run 1 (`--seed 42`) | Run 2 (`--seed 7`) | Difference ($\Delta$) |
|---|:---:|:---:|:---:|
| **Optimal Threshold ($\tau$)** | **0.46** | **0.44** | -0.02 |
| **Validation Accuracy** | 99.24% | 99.24% | 0.00% |
| **Test Accuracy** | **99.36%** | **98.83%** | -0.53% |
| **False Acceptance Rate (FAR)** | 2.27% | 1.16% | -1.11% |
| **False Rejection Rate (FRR)** | 0.26% | 1.18% | +0.92% |
| **Known Identification Rate** | 99.74% | 98.82% | -0.92% |
| **Gallery Embeddings Enrolled** | 96 | 97 | +1 |
| **Inference Speed** | 8.73 FPS | 8.60 FPS | -0.13 FPS |

---

## 7. Key Findings & Discussion for Internship Report

1. **High Discrimination Power**:
   - Both splits demonstrate strong separation between enrolled users and unknown impostors.
   - At the optimal threshold ($\tau \approx 0.44 - 0.46$), the test accuracy remains consistently between **98.8% and 99.4%**.
2. **Threshold Operating Point**:
   - The default OpenCV SFace recommended cosine threshold is often ~0.363. On this uncropped dataset, $\tau = 0.363$ yielded high FAR (18.6% to 38.1%). Choosing $\tau \approx 0.44 - 0.46$ substantially suppresses impostor acceptances ($< 2.3\%$) while keeping false rejections low ($< 1.2\%$).
3. **Face Detection Drop Rate (23.7%)**:
   - Out of 2,562 total images, 607 images had no face detected. The primary reason is the strict confidence threshold `0.9` configured in `evaluate_facevision.py`. While this prevents false positive face crops from polluting the recognizer, it filters out challenging images (occluded, extreme angles, or blurry).
4. **Real-time Feasibility on CPU**:
   - Processing detection, crop alignment, and SFace feature extraction averaged **~115 ms per frame** (~8.6–8.7 FPS) on a dual-core Intel Core i3 mobile CPU without GPU acceleration, confirming real-time feasibility for webcam applications.
