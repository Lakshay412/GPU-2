import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF
import time
import sys
import os
import argparse
import csv

def check_gpu():
    if torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")

def process_image(input_path, output_dir, device, benchmark_csv=None, run_id=1):
    print(f"\nProcessing {input_path} on {device}...")
    
    times = {'run_id': run_id, 'image': os.path.basename(input_path), 'device': str(device)}
    
    # Load image
    start_io = time.time()
    img = Image.open(input_path).convert('RGB')
    tensor_img = TF.to_tensor(img).unsqueeze(0).to(device)
    torch.cuda.synchronize() if device.type == 'cuda' else None
    times['io_load'] = time.time() - start_io
    
    # 1. Grayscale Conversion
    start_compute = time.time()
    weights = torch.tensor([[[[0.299]], [[0.587]], [[0.114]]]], device=device)
    gray_tensor = F.conv2d(tensor_img, weights)
    torch.cuda.synchronize() if device.type == 'cuda' else None
    times['grayscale'] = time.time() - start_compute
    
    # 2. Gaussian Blur
    start_compute = time.time()
    kernel_size = 5
    sigma = 1.0
    cord = torch.arange(kernel_size, dtype=torch.float32, device=device) - kernel_size // 2
    gaussian_kernel = torch.exp(-(cord**2) / (2 * sigma**2))
    gaussian_kernel = gaussian_kernel / gaussian_kernel.sum()
    gaussian_kernel_2d = gaussian_kernel.view(1, 1, kernel_size, 1) * gaussian_kernel.view(1, 1, 1, kernel_size)
    
    blur_tensor = F.conv2d(gray_tensor, gaussian_kernel_2d, padding=kernel_size//2)
    torch.cuda.synchronize() if device.type == 'cuda' else None
    times['blur'] = time.time() - start_compute

    # 3. Sobel Edge Detection
    start_compute = time.time()
    sobel_x = torch.tensor([[[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]]], dtype=torch.float32, device=device)
    sobel_y = torch.tensor([[[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]]], dtype=torch.float32, device=device)
    
    edge_x = F.conv2d(blur_tensor, sobel_x, padding=1)
    edge_y = F.conv2d(blur_tensor, sobel_y, padding=1)
    edge_tensor = torch.sqrt(edge_x**2 + edge_y**2)
    edge_tensor = edge_tensor / edge_tensor.max()
    torch.cuda.synchronize() if device.type == 'cuda' else None
    times['sobel_edge'] = time.time() - start_compute
    
    # 4. Sharpen
    start_compute = time.time()
    sharpen_kernel = torch.tensor([[[[0, -1, 0], [-1, 5, -1], [0, -1, 0]]]], dtype=torch.float32, device=device)
    sharpen_tensor = F.conv2d(gray_tensor, sharpen_kernel, padding=1)
    sharpen_tensor = torch.clamp(sharpen_tensor, 0, 1)
    torch.cuda.synchronize() if device.type == 'cuda' else None
    times['sharpen'] = time.time() - start_compute

    # Save Images
    start_io = time.time()
    os.makedirs(output_dir, exist_ok=True)
    
    gray_img = TF.to_pil_image(gray_tensor.squeeze(0).cpu())
    blur_img = TF.to_pil_image(blur_tensor.squeeze(0).cpu())
    edge_img = TF.to_pil_image(edge_tensor.squeeze(0).cpu())
    sharpen_img = TF.to_pil_image(sharpen_tensor.squeeze(0).cpu())
    
    base_name = os.path.basename(input_path).split('.')[0]
    dev_str = str(device)
    gray_img.save(os.path.join(output_dir, f"{base_name}_{dev_str}_gray.jpg"))
    blur_img.save(os.path.join(output_dir, f"{base_name}_{dev_str}_blur.jpg"))
    edge_img.save(os.path.join(output_dir, f"{base_name}_{dev_str}_edge.jpg"))
    sharpen_img.save(os.path.join(output_dir, f"{base_name}_{dev_str}_sharpen.jpg"))
    times['io_save'] = time.time() - start_io
    times['total_time'] = sum([v for k,v in times.items() if k not in ['run_id', 'image', 'device']])
    
    if benchmark_csv:
        write_headers = not os.path.exists(benchmark_csv)
        with open(benchmark_csv, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(times.keys()))
            if write_headers:
                writer.writeheader()
            writer.writerow(times)

    print(f"Results saved to {output_dir}/")
    print(f"Total time (compute + IO): {times['total_time']:.4f}s")
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Image Processing Pipeline via PyTorch")
    parser.add_argument('--inputs', nargs='+', required=True, help="Input images")
    parser.add_argument('--output', required=True, help="Output directory")
    parser.add_argument('--device', type=str, choices=['cpu', 'cuda', 'auto'], default='auto')
    parser.add_argument('--benchmark', type=str, help="Path to csv for benchmark output")
    parser.add_argument('--runs', type=int, default=1, help="Number of times to run for benchmarking")
    args = parser.parse_args()
    
    if args.device == 'auto':
        device = check_gpu()
    else:
        if args.device == 'cuda' and not torch.cuda.is_available():
            print("CUDA requested but not available. Falling back to CPU.", file=sys.stderr)
            device = torch.device('cpu')
        else:
            device = torch.device(args.device)
        
    for run in range(1, args.runs + 1):
        for img_path in args.inputs:
            process_image(img_path, args.output, device, args.benchmark, run)
