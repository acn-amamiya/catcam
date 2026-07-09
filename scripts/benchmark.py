"""
benchmark.py - Inference speed comparison: CPU vs Coral (EdgeTPU)

Usage:
    python benchmark.py [--images-dir PATH] [--runs N]

Requirements:
    - cat_classifier.tflite         (CPU model)
    - cat_classifier_edgetpu.tflite (Coral model)
    - tflite-runtime
    - libedgetpu (system library)
    - opencv-python-headless
    - numpy<2
"""

import argparse
import os
import time
import glob

import cv2
import numpy as np
from PIL import Image
import tflite_runtime.interpreter as tflite

# ============================================================
# Settings
# ============================================================
BASE_DIR         = '/home/pi/cat_project'
CPU_MODEL_PATH   = os.path.join(BASE_DIR, 'models/cat_classifier.tflite')
CORAL_MODEL_PATH = os.path.join(BASE_DIR, 'models/cat_classifier_edgetpu.tflite')
LABELS_PATH      = os.path.join(BASE_DIR, 'models/labels.txt')
DEFAULT_IMG_DIR  = os.path.join(BASE_DIR, 'dataset/unknown')
IMG_SIZE         = (224, 224)
DEFAULT_RUNS     = 100   # Number of inference runs per mode

# ============================================================
# Utilities
# ============================================================
def load_labels(path):
    """Load label names from a text file (one label per line)."""
    if not os.path.exists(path):
        return []
    with open(path, 'r') as f:
        return [line.strip() for line in f.readlines()]


def load_images(img_dir, max_images=50):
    """Load images from directory and preprocess to PIL format."""
    patterns = ['*.jpg', '*.jpeg', '*.png']
    paths = []
    for p in patterns:
        paths.extend(glob.glob(os.path.join(img_dir, p)))
    paths = sorted(paths)[:max_images]

    if not paths:
        print(f"[WARN] No images found in {img_dir}")
        print("       Using random noise images instead.")
        return [
            Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
            for _ in range(10)
        ]

    images = []
    for p in paths:
        img_bgr = cv2.imread(p)
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb).resize(IMG_SIZE)
        images.append(img_pil)

    print(f"Loaded {len(images)} images from {img_dir}")
    return images


def set_input_tensor(interpreter, image):
    """Set input tensor from PIL image."""
    input_details = interpreter.get_input_details()[0]
    tensor = np.array(image, dtype=np.uint8)
    interpreter.set_tensor(input_details['index'], tensor[np.newaxis, ...])


def get_top1(interpreter):
    """Get top-1 (label_id, score) from output tensor."""
    output_details = interpreter.get_output_details()[0]
    output = interpreter.get_tensor(output_details['index'])[0]
    top_id = int(np.argmax(output))
    # Dequantize if output is uint8
    if output.dtype == np.uint8:
        scale, zero_point = output_details['quantization']
        score = float(output[top_id] - zero_point) * scale
    else:
        score = float(output[top_id])
    return top_id, score


def print_separator():
    print('=' * 55)


# ============================================================
# CPU benchmark
# ============================================================
def run_cpu_benchmark(images, runs, labels):
    print_separator()
    print('  CPU (TFLite runtime, no accelerator)')
    print_separator()

    if not os.path.exists(CPU_MODEL_PATH):
        print(f"[ERROR] CPU model not found: {CPU_MODEL_PATH}")
        return None

    try:
        interpreter = tflite.Interpreter(model_path=CPU_MODEL_PATH)
    except Exception as e:
        print(f"[ERROR] Failed to load CPU model: {e}")
        return None

    interpreter.allocate_tensors()

    # Warmup
    print("Warming up...")
    for img in images[:3]:
        set_input_tensor(interpreter, img)
        interpreter.invoke()

    # Benchmark
    times = []
    n = len(images)
    for i in range(runs):
        img = images[i % n]
        t0 = time.perf_counter()
        set_input_tensor(interpreter, img)
        interpreter.invoke()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)  # ms

    label_id, score = get_top1(interpreter)
    label = labels[label_id] if label_id < len(labels) else str(label_id)

    avg_ms = sum(times) / len(times)
    min_ms = min(times)
    max_ms = max(times)
    fps    = 1000 / avg_ms

    print(f"  Runs           : {runs}")
    print(f"  Avg latency    : {avg_ms:.1f} ms")
    print(f"  Min latency    : {min_ms:.1f} ms")
    print(f"  Max latency    : {max_ms:.1f} ms")
    print(f"  Throughput     : {fps:.1f} FPS")
    print(f"  Last result    : {label} ({score:.2f})")

    return {'avg_ms': avg_ms, 'min_ms': min_ms, 'max_ms': max_ms, 'fps': fps}


# ============================================================
# Coral (EdgeTPU) benchmark
# ============================================================
def run_coral_benchmark(images, runs, labels):
    print_separator()
    print('  Coral USB Accelerator (EdgeTPU)')
    print_separator()

    if not os.path.exists(CORAL_MODEL_PATH):
        print(f"[ERROR] Coral model not found: {CORAL_MODEL_PATH}")
        return None

    try:
        interpreter = tflite.Interpreter(
            model_path=CORAL_MODEL_PATH,
            experimental_delegates=[tflite.load_delegate('/usr/lib/aarch64-linux-gnu/libedgetpu.so.1')]
        )
    except Exception as e:
        print(f"[ERROR] Failed to load Coral model: {e}")
        print("        Check that Coral USB is connected and libedgetpu is installed.")
        return None

    interpreter.allocate_tensors()

    # Warmup (first inference on Coral is slower due to model loading)
    print("Warming up (model loading on EdgeTPU)...")
    for img in images[:5]:
        set_input_tensor(interpreter, img)
        interpreter.invoke()

    # Benchmark
    times = []
    n = len(images)
    for i in range(runs):
        img = images[i % n]
        t0 = time.perf_counter()
        set_input_tensor(interpreter, img)
        interpreter.invoke()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)  # ms

    label_id, score = get_top1(interpreter)
    label = labels[label_id] if label_id < len(labels) else str(label_id)

    avg_ms = sum(times) / len(times)
    min_ms = min(times)
    max_ms = max(times)
    fps    = 1000 / avg_ms

    print(f"  Runs           : {runs}")
    print(f"  Avg latency    : {avg_ms:.1f} ms")
    print(f"  Min latency    : {min_ms:.1f} ms")
    print(f"  Max latency    : {max_ms:.1f} ms")
    print(f"  Throughput     : {fps:.1f} FPS")
    print(f"  Last result    : {label} ({score:.2f})")

    return {'avg_ms': avg_ms, 'min_ms': min_ms, 'max_ms': max_ms, 'fps': fps}


# ============================================================
# Summary
# ============================================================
def print_summary(cpu_result, coral_result):
    print_separator()
    print('  Summary')
    print_separator()

    if cpu_result and coral_result:
        speedup = cpu_result['avg_ms'] / coral_result['avg_ms']
        print(f"  CPU  avg : {cpu_result['avg_ms']:>7.1f} ms  ({cpu_result['fps']:>5.1f} FPS)")
        print(f"  Coral avg: {coral_result['avg_ms']:>7.1f} ms  ({coral_result['fps']:>5.1f} FPS)")
        print(f"  Speedup  : {speedup:.1f}x  (Coral vs CPU)")
    elif cpu_result:
        print(f"  CPU  avg : {cpu_result['avg_ms']:>7.1f} ms  ({cpu_result['fps']:>5.1f} FPS)")
        print("  Coral    : not measured")
    elif coral_result:
        print("  CPU      : not measured")
        print(f"  Coral avg: {coral_result['avg_ms']:>7.1f} ms  ({coral_result['fps']:>5.1f} FPS)")

    print_separator()


# ============================================================
# Entry point
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='CPU vs Coral inference benchmark')
    parser.add_argument('--images-dir', default=DEFAULT_IMG_DIR,
                        help=f'Directory containing test images (default: {DEFAULT_IMG_DIR})')
    parser.add_argument('--runs', type=int, default=DEFAULT_RUNS,
                        help=f'Number of inference runs (default: {DEFAULT_RUNS})')
    parser.add_argument('--cpu-only',   action='store_true', help='Run CPU benchmark only')
    parser.add_argument('--coral-only', action='store_true', help='Run Coral benchmark only')
    args = parser.parse_args()

    labels = load_labels(LABELS_PATH)
    images = load_images(args.images_dir)

    print_separator()
    print('  Inference Benchmark: CPU vs Coral')
    print(f'  Images : {len(images)} (cycling over {args.runs} runs)')
    print_separator()

    cpu_result   = None
    coral_result = None

    if not args.coral_only:
        cpu_result = run_cpu_benchmark(images, args.runs, labels)

    if not args.cpu_only:
        coral_result = run_coral_benchmark(images, args.runs, labels)

    print_summary(cpu_result, coral_result)


if __name__ == '__main__':
    main()
