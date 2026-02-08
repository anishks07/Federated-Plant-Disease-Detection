
import matplotlib.pyplot as plt
import numpy as np

# Data
rounds = np.arange(0, 11)

# MobileNetV2 Data (From RESEARCH_LOG.md)
# R0 (Pre-train): 98.99
mobilenet_acc = [98.99, 84.12, 86.18, 88.34, 89.66, 90.36, 90.56, 91.09, 91.87, 91.47, 91.65]

# ResNet50 Data (From Previous Logs)
# R0 (Pre-train): 98.50
# Note: ResNet50 converged around 91.13%
resnet_acc = [98.50, 82.92, 86.14, 88.43, 89.78, 90.03, 90.74, 91.13, 91.13, 91.13, 91.13]

plt.figure(figsize=(12, 8))

# Plot Lines
plt.plot(rounds, mobilenet_acc, marker='o', linewidth=3, label='MobileNetV2 (2.6M Params)', color='#2ca02c')
plt.plot(rounds, resnet_acc, marker='s', linewidth=2, linestyle='--', label='ResNet50 (23.5M Params)', color='#d62728')

# Highlight Target Area
plt.axhline(y=90, color='gray', linestyle=':', alpha=0.5, label='90% Target')
plt.axhline(y=91.13, color='blue', linestyle='-.', alpha=0.3, label='ResNet50 Converged (91.13%)')

# Annotations
plt.annotate('MobileNet\n(91.87%)', xy=(8, 91.87), xytext=(8, 94),
             arrowprops=dict(facecolor='black', shrink=0.05),
             fontsize=12, ha='center', color='green', fontweight='bold')

plt.annotate('ResNet Converged', xy=(7, 91.13), xytext=(7, 88),
             arrowprops=dict(facecolor='black', shrink=0.05),
             fontsize=10, ha='center', color='red')

# Formatting
plt.title('Federated Learning Performance: MobileNetV2 vs ResNet50', fontsize=16, fontweight='bold')
plt.xlabel('Communication Round', fontsize=14)
plt.ylabel('Global Accuracy (%)', fontsize=14)
plt.xticks(rounds)
plt.yticks(np.arange(80, 101, 2))
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend(fontsize=12, loc='lower right')
plt.tight_layout()

# Save
output_path = '/Users/mac/Downloads/anti cap/Federated_learning_research_paper_implementation/MobileNet/mobilenet_vs_resnet_comparison.png'
plt.savefig(output_path, dpi=300)
print(f"Graph saved to {output_path}")
