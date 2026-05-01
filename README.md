# GPU Accelerated Image Processing Pipeline - Capstone Project

## 🌟 Overview
This capstone project features a heavily optimized image processing pipeline built in Python, leveraging **PyTorch** for **CUDA GPU acceleration**. The script rigorously benchmarks several spatial filters—such as Grayscale conversion, Gaussian Blur, Sobel Edge Detection, and Sharpening—to compare processing times between CPU and GPU hardware.

It fulfills the final deliverables for the **CUDA Advanced Libraries** course.

## 📁 File Structure

The project has been flattened for simplicity. All execution takes place in the root directory:

- `image_pipeline.py`: The main PyTorch script implementing tensor-based convolutions.
- `imageRotationNPP.cpp`: C++ fallback or supplementary code for NVIDIA Performance Primitives.
- `requirements.txt`: Python package dependencies.
- Images (`dog.jpg`, `eagle.jpg`, `kite.jpg`, `Lena.png`): Input sample images.
- Generated processed images (e.g., `*_gray.jpg`, `*_edge.jpg`, `*_blur.jpg`).
- `benchmark_results.csv`: Logs containing timing overhead metrics.
- `presentation.md` & `presentation.pdf`: Final capstone presentation and slides.

## 🚀 Setup & Execution

1. **Install Dependencies:**
   Ensure you have Python 3 installed. You can install all necessary packages via pip:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run Benchmark & Pipeline:**
   Execute the `image_pipeline.py` script directly from the root structure, passing input images and pointing output to the same directory. To benchmark on both CPU and GPU:
   ```bash
   # CPU Benchmark
   python image_pipeline.py --inputs eagle.jpg dog.jpg kite.jpg --output ./ --device cpu --benchmark benchmark_results.csv --runs 5

   # GPU Benchmark (if CUDA is accessible)
   python image_pipeline.py --inputs eagle.jpg dog.jpg kite.jpg --output ./ --device cuda --benchmark benchmark_results.csv --runs 5
   ```

3. **Verify Execution:**
   - The processed images will appear immediately inside the same root directory.
   - Comprehensive timing logs directly comparing CPU vs. GPU overhead exist inside `benchmark_results.csv`.
