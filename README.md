# UCS547 – Accelerated Data Science (GPU Computing) Assignments

Coursework for **UCS547 Accelerated Data Science** at Thapar Institute of Engineering & Technology. The assignments move from NumPy basics to CUDA C kernels, Thrust, Numba, CuPy, NVIDIA DALI and RAPIDS (cuDF, cuML), and compare GPU speed against CPU code.

**Author:** Vaibhav Sharma (B.E. ECE, CS Minor, Thapar Institute of Engineering & Technology)

---

## Assignments

| Notebook | Topic | What it covers |
|----------|-------|----------------|
| `ADSass1.ipynb` | NumPy fundamentals | Array reversal, equality checks, most-frequent values, matrix row and column sums |
| `AssignDS2.ipynb` | CUDA C basics | First CUDA kernels, thread and block indexing, host-to-device memory transfer, debugging common CUDA errors |
| `ASSIGNDS3.ipynb` | CUDA kernels and Thrust | Vector addition, dot product, matrix multiplication, parallel sum and sort with Thrust; CPU vs CUDA vs Thrust vs RAPIDS cuDF timing comparison |
| `ASSIGNDS4.ipynb` | Numba JIT and GPU kernels | `@cuda.jit` kernels (float32 vs float64), histogram (Python vs NumPy vs Numba), Monte Carlo estimation of π with `@njit`, `@vectorize` image brightness adjustment (standard vs parallel), logistic regression, 2D matrix addition |
| `Assignment5ADS.ipynb` | GPU image pipelines | CPU vs GPU image pipeline (grayscale conversion and resizing with CuPy), nvJPEG and YCbCr concepts, an **NVIDIA DALI** data-loading pipeline on the Oxford-IIIT Pet images |
| `AssignmentDS6.ipynb` | RAPIDS data science | Loading and preprocessing the UCI Adult dataset with **cuDF**, histogram and quantile binning with CuPy vs NumPy, **cuML** Random Forest vs scikit-learn (Adult and Breast Cancer datasets) |

---

## Sample Results

| Experiment | Baseline | Accelerated |
|------------|----------|-------------|
| Vector addition (ASSIGNDS3) | 40.76 ms (CPU) | 0.24 ms (CUDA kernel) |
| Monte Carlo π (ASSIGNDS4) | 1.19 s (pure Python) | 0.052 s (Numba `@njit`), 22.6× faster |
| Polynomial kernel, float64 (ASSIGNDS4) | 0.048 s (CPU) | 0.010 s (Numba CUDA), 4.8× faster |
| Random Forest, Breast Cancer data (AssignmentDS6) | scikit-learn | cuML 1.67× faster, same 96.5% accuracy |

The notebooks also record cases where the GPU is slower, such as small inputs where data-transfer overhead dominates.

---

## Tech Stack

CUDA C (nvcc) · Thrust · Numba · CuPy · NVIDIA DALI · RAPIDS cuDF and cuML · NumPy · pandas · scikit-learn · XGBoost · OpenCV · PyTorch / torchvision · Matplotlib

---

## Getting Started

1. Open any notebook in **Google Colab** (each has an "Open in Colab" badge) and choose a **GPU runtime**. Colab already includes the CUDA compiler (`nvcc`).
2. Install the Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the cells in order. CUDA C programs are written with `%%writefile`, compiled with `nvcc` and run from the notebook.
