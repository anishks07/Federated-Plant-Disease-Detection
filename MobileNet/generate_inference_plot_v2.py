
import matplotlib.pyplot as plt
import numpy as np

# Data
# Latency in milliseconds (ms)
models = ['ResNet50', 'MobileNetV2']
cpu_times = [218.46, 141.38]
gpu_times = [58.17, 81.31]

x = np.arange(len(models))  # the label locations
width = 0.35  # the width of the bars

fig, ax = plt.subplots(figsize=(10, 7))
rects1 = ax.bar(x - width/2, cpu_times, width, label='CPU', color='#4c72b0')
rects2 = ax.bar(x + width/2, gpu_times, width, label='GPU', color='#55a868')

# Add some text for labels, title and custom x-axis tick labels, etc.
ax.set_ylabel('Inference Time (ms)', fontsize=14)
ax.set_title('Inference Latency Comparison', fontsize=16, fontweight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=12)
ax.legend(fontsize=12)

# Grid
ax.yaxis.grid(True, linestyle='--', alpha=0.7)
ax.set_axisbelow(True)

# Bar Labels
def autolabel(rects):
    """Attach a text label above each bar in *rects*, displaying its height."""
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.1f} ms',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=11, fontweight='bold')

autolabel(rects1)
autolabel(rects2)

fig.tight_layout()

# Save
output_path = '/Users/mac/Downloads/anti cap/Federated_learning_research_paper_implementation/MobileNet/inference_speed_comparison_v2.png'
plt.savefig(output_path, dpi=300)
print(f"Chart saved to {output_path}")
