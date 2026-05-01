# 🚀 CUDA Advanced Libraries - Capstone Project
**Project:** Accelerated Image Processing Pipeline 

---

## 🌟 1. Project Overview
- **Objective:** Construct a blazingly fast image processing pipeline built heavily around GPU acceleration using PyTorch.
- **Motivation:** Visual filters rely heavily on dense matrix convolutions—operations that scale flawlessly utilizing CUDA’s extreme parallelization capabilities.
- **Expected Outcome:** An automatable benchmarking tool accurately calculating raw compute time between CPU constraints and GPU optimizations.

---

## 🛠️ 2. Architecture & Technologies
- **Language Stack:** Python 3 alongside C++ (NPP snippets)
- **Primary Framework:** PyTorch for Tensor-driven operations
- **Supporting Media Utilities:** Pillow & TorchVision
- **Execution Pipeline Phases:**
  1. Grayscale Manual Kernel Convolution
  2. Gaussian Blur (via 5x5 convolution space)
  3. Sobel Edge Detection Engine (Simultaneous X & Y kernels)
  4. Advanced Image Sharpening Overlays

---

## ⚡ 3. CPU vs GPU Benchmarking
The project produces a flat `benchmark_results.csv` that precisely records I/O and arithmetic processing gaps.

### Key Observations 🔍
- **Memory Transfer Cost:** PCIe transfers between host and device initially show overhead, easily countered with extensive batched jobs.
- **Compute Dominated:** High spatial calculations (like Edge Detection and Blurs) see incredible performance multipliers on GPU compute profiles.
- **Scalable Impact:** Unlocks enterprise-level batch throughput for ultra high-resolution (8K+) media.

---

## 📊 4. Running the Codebase
The application has recently been streamlined effectively into a completely flattened, folderless structure.

```bash
python image_pipeline.py --inputs *.jpg --output ./ --device cuda
```
**Mechanism Overview:**
- Processes input file arguments instantly.
- Drops manipulated variations (e.g., `*_gray.jpg`, `*_sharpen.jpg`) into the same directory root.
- Injects timestamp stats directly into the core CSV layout.

---

## 🎯 5. Conclusion
- Utilized robust parallel patterns abstracted elegantly behind PyTorch’s ATen interface.
- Effectively quantified computational costs measuring sequential filtering routines.
- Architected a streamlined, folderless project layout ready for widespread scalability!
