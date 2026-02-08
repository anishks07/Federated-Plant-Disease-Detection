
import time
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2, ResNet50
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model

# Configuration
INPUT_SHAPE = (160, 160, 3)
NUM_CLASSES = 2
NUM_ITERATIONS = 50

print(f"🚀 Starting Inference Speed Test")
# Force CPU to simulate approximate relative performance on Edge Devices (Pi)
# and avoid GPU dispatch overhead for small models/batches
tf.config.set_visible_devices([], 'GPU')

print(f"🚀 Starting Inference Speed Test (CPU Mode)")
print(f"⚙️  Platform: CPU (Simulating Edge Device)")
print(f"🖼️  Input Shape: {INPUT_SHAPE}")
print(f"🔄 Iterations: {NUM_ITERATIONS}")
print("-" * 50)

def build_mobilenet():
    base = MobileNetV2(input_shape=INPUT_SHAPE, include_top=False, weights=None)
    x = GlobalAveragePooling2D()(base.output)
    output = Dense(NUM_CLASSES, activation='softmax')(x)
    return Model(inputs=base.input, outputs=output)

def build_resnet():
    base = ResNet50(input_shape=INPUT_SHAPE, include_top=False, weights=None)
    x = GlobalAveragePooling2D()(base.output)
    output = Dense(NUM_CLASSES, activation='softmax')(x)
    return Model(inputs=base.input, outputs=output)

def measure_inference(model, name):
    # Dummy input
    dummy_input = np.random.random((1,) + INPUT_SHAPE).astype(np.float32)
    
    # Warmup
    print(f"🔥 Warming up {name}...")
    for _ in range(5):
        model.predict(dummy_input, verbose=0)
        
    # Timing
    print(f"⏱️  Measuring {name}...")
    start_time = time.time()
    for _ in range(NUM_ITERATIONS):
        model.predict(dummy_input, verbose=0)
    end_time = time.time()
    
    total_time = end_time - start_time
    avg_time_ms = (total_time / NUM_ITERATIONS) * 1000
    
    print(f"✅ {name} Done.")
    return avg_time_ms

# Build & Measure
print("\n🏗️  Building Models...")
mobilenet = build_mobilenet()
resnet = build_resnet()
print("Models Built.\n")

mn_time = measure_inference(mobilenet, "MobileNetV2")
rn_time = measure_inference(resnet, "ResNet50")

# Results
print("\n" + "=" * 50)
print("🏆 FINAL RESULTS (Average Latency per Image)")
print("=" * 50)
print(f"🐘 ResNet50:    {rn_time:.2f} ms")
print(f"🐆 MobileNetV2: {mn_time:.2f} ms")
print("-" * 50)

speedup = rn_time / mn_time
print(f"⚡ Speedup: MobileNetV2 is {speedup:.2f}x faster!")
print("=" * 50)
