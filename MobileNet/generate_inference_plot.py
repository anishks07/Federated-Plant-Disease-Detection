
import matplotlib.pyplot as plt
import numpy as np

# Data from inference_speed_test.py
models = ['ResNet50', 'MobileNetV2']
times = [218.46, 141.38]  # ms
colors = ['#d62728', '#2ca02c']  # Red (ResNet), Green (MobileNet)

plt.figure(figsize=(10, 7))

# Create Bar Plot
bars = plt.bar(models, times, color=colors, width=0.6)

# Add Values on Top
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.1f} ms',
             ha='center', va='bottom', fontsize=14, fontweight='bold')

# Speedup Arrow/Annotation
speedup = times[0] / times[1]
plt.annotate(f'{speedup:.2f}x Faster ⚡', 
             xy=(1, 141.38), xytext=(1, 180),
             arrowprops=dict(facecolor='black', shrink=0.05),
             ha='center', fontsize=12, fontweight='bold', color='green')

# Formatting
plt.title('Inference Latency: ResNet50 vs MobileNetV2 (CPU)', fontsize=16, fontweight='bold')
plt.ylabel('Inference Time per Image (ms)', fontsize=14)
plt.xlabel('Model Architecture', fontsize=14)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.ylim(0, 250)  # Give some headroom for text

# Add "Lower is Better" text
plt.text(0.5, 230, '⬇️ Lower is Better', ha='center', fontsize=12, color='gray', style='italic')

plt.tight_layout()

# Save
output_path = '/Users/mac/Downloads/anti cap/Federated_learning_research_paper_implementation/MobileNet/inference_speed_comparison.png'
plt.savefig(output_path, dpi=300)
print(f"Chart saved to {output_path}")
