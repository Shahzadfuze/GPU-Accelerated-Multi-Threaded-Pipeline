# Multi-GPU Spectral Analysis of Whole-Slide Pathology Images
 
**ECE 4822 Final Project · Temple University · Fall 2025**
 
A PyTorch pipeline that splits gigapixel breast-pathology slides into 256×256 windows, then blurs, Fourier-transforms and histograms every window, spreading the work across four NVIDIA A40 GPUs.
 
**Result:** 55.27 seconds of compute per whole-slide image, the 3rd-fastest submission in the class.
 
---
 
## Overview
 
The [TUH Digital Pathology Breast](https://isip.piconepress.com/projects/nsf_dpath/) dataset contains 3,505 whole-slide images (`.svs`), some larger than 65,536 × 49,152 pixels, and is planned to grow toward 100,000 images. One slide can produce hundreds of thousands of image windows, so running a 2D FFT on each window one at a time on a CPU takes far too long.
 
This project builds a batched, multi-GPU pipeline that computes a frequency-domain fingerprint for every window of every slide. It then reports the mean and standard deviation of those fingerprints across the whole dataset.
 
## Pipeline
 
![Pipeline diagram](docs/pipeline.png)
 
| Stage | What happens |
|---|---|
| **1. Window extraction** | Each slide is cut into 256×256 RGB windows. Tiles are read in parallel with `nedc_image_tools`' multithreaded reader. |
| **2. Gaussian blur** | 7×7 kernel, σ = 1.0, applied as two separable 1D convolutions (horizontal, then vertical). |
| **3. 2D FFT** | `torch.fft.fft2` on each colour channel, with `fftshift` to move the zero-frequency term to the centre. |
| **4. Log magnitude** | Power converted to decibels, `10·log10(|F|² + 1e-12)`, then averaged over the R, G and B channels. |
| **5. Histogram** | Each window's 256×256 spectrum goes into 16 equal-width bins. |
| **6. Statistics** | Mean and standard deviation of each bin across every window in the dataset. |
 
### Why a separable Gaussian?
 
A 2D Gaussian is the product of two 1D Gaussians:
 
$$
G(x, y) = \frac{1}{2\pi\sigma^2} e^{-\frac{x^2 + y^2}{2\sigma^2}} = G(x)\,G(y)
$$
 
So instead of one k×k convolution (k² multiplies per pixel), the pipeline runs two 1D passes (2k multiplies per pixel). With k = 7 that is 14 multiplies instead of 49. Both passes use grouped `conv2d`, so every colour channel is filtered independently in a single kernel launch.
 
```python
kernel_h = kernel.view(1, 1, 1, -1).repeat(C, 1, 1, 1)
blurred_h = F.conv2d(imgs, kernel_h, padding=(0, radius), groups=C)
 
kernel_v = kernel.view(1, 1, -1, 1).repeat(C, 1, 1, 1)
blurred  = F.conv2d(blurred_h, kernel_v, padding=(radius, 0), groups=C)
```
 
## Multi-GPU design
 
The windows are not sent to the GPU one by one. They are stacked into batches of **64 windows per GPU**, each a single `(64, 3, 256, 256)` tensor, which cuts host-to-device transfers by 64×. Each step of the loop hands one batch to each GPU in turn:
 
```
batch_start = 0     → GPU 0: windows 0–63    GPU 1: 64–127   GPU 2: 128–191   GPU 3: 192–255
batch_start = 256   → GPU 0: windows 256–319 GPU 1: 320–383  ...
```
 
```python
for batch_start in range(0, num_patches, batch_size * num_gpus):
    for gpu_idx in range(num_gpus):
        s = batch_start + gpu_idx * batch_size
        e = min(s + batch_size, num_patches)
        if s >= num_patches:
            break
        h = process_patches_batch(patches[s:e], sigma, radius, bins, f"cuda:{gpu_idx}")
        batch_outputs.append(h)
```
 
All of the maths (convolution, FFT, `histc`) runs on PyTorch's CUDA kernels. Only the 16-value histograms go back to the CPU.
 
### Memory budget
 
| Item | Size |
|---|---|
| One window (256×256×3, float32) | ~768 KB |
| One batch of 64 windows | ~49 MB |
| Peak usage per GPU (inputs + blur + complex FFT + buffers) | ~4–5 GB of 46 GB |
 
That leaves a lot of headroom on the A40s, so larger batches are an obvious next step (see below).
 
## Results
 
| Metric | Value |
|---|---|
| Hardware | 4× NVIDIA A40 (46 GB GDDR6, 10,752 CUDA cores each), `nedc_012` server |
| Batch size | 64 windows per GPU (256 per step) |
| **Compute time per image** | **55.27 s** (3rd best in class) |
 
Each window has 256 × 256 = 65,536 spectral values spread over 16 bins, so the average bin count is about 4,096 per window.
 
## Usage
 
```bash
# Process every .svs file under the dataset root
python3 myaverager.py
 
# Process only the first N files (useful for quick benchmarks)
python3 myaverager.py 10
```
 
The dataset root is set in `main()`:
 
```python
root_dir = "/data/isip/data/tuh_dpath_breast/deidentified/v3.0.0/svs"
```
 
Tunable parameters:
 
| Parameter | Default | Meaning |
|---|---|---|
| `sigma` | 1.0 | Gaussian standard deviation |
| `radius` | 3 | Kernel half-width (kernel size = 2·radius + 1 = 7) |
| `bins` | 16 | Histogram bins |
| `tile_size` | 256 | Window size in pixels |
| `batch_size` | 64 | Windows per GPU per step |
 
Example output:
 
```
===== FINAL SUMMARY =====
Total patches processed: ...
Histogram mean per bin:
tensor([...])
Histogram std per bin:
tensor([...])
Total time: ... sec
Patches/sec: ...
```
 
### Requirements
 
- Python 3, PyTorch (with CUDA), torchvision, NumPy
- One or more CUDA GPUs (the script exits if none are found)
- `nedc_image_tools`: the Neural Engineering Data Consortium's slide reader, available on the NEDC servers
## What I'd improve next
 
- **Bigger batches.** Peak memory is only about 10% of each GPU, so batches of 128–256 would keep the GPUs busier.
- **Overlapping I/O with compute.** Tile reading and GPU work currently happen one after the other. Prefetching the next slide's tiles on a background thread would hide most of the I/O time.
- **Parallel GPU launches.** GPUs are given work one at a time in a Python loop. Running one worker per GPU (CUDA streams or `torch.multiprocessing`) would let all four work at the same moment.
- **Mixed precision.** FP16 for the blur stage would halve memory traffic.
- **Vectorised histograms.** Replace the per-window `histc` loop with a single batched bucketize-and-scatter.
- **Tuning windows and stride.** Sweep window size and frame spacing to find the best accuracy/speed trade-off.
## What I learned
 
This was my first time scaling a GPU workload past a single device. The main lesson was that the arithmetic is rarely the bottleneck: moving data in and out of the GPU, and keeping every GPU fed, are what decide throughput. Batching, separable filters and keeping intermediate results on the device made the biggest difference.
 
---
 
**Shahzad Khan** · [shahzadfuze.dev](https://shahzadfuze.dev) · shahzad.khan@temple.edu
 
