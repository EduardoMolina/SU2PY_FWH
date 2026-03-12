import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

data = np.loadtxt('/home/riddhi/SU2PY_FWH/Observer_Noise.dat', comments='#')
time = data[:, 0]
observers = data[:, 1:]

# Subtract linear trend from each observer to remove drift
from numpy.polynomial import polynomial as P
observers_detrended = np.zeros_like(observers)
for i in range(4):
    coeffs = np.polyfit(time, observers[:, i], 1)
    trend = np.polyval(coeffs, time)
    observers_detrended[:, i] = observers[:, i] - trend

labels = ['Observer 0 (top, 0°)', 'Observer 1 (right, 90°)',
          'Observer 2 (bottom, 180°)', 'Observer 3 (left, 270°)']
colors = ['#2E75B6', '#E74C3C', '#27AE60', '#F39C12']

fig, axes = plt.subplots(2, 1, figsize=(10, 8))

ax = axes[0]
for i in range(4):
    ax.plot(time, observers_detrended[:, i], color=colors[i],
            label=labels[i], linewidth=1.5)
ax.set_xlabel('Observer Time (s)', fontsize=11)
ax.set_ylabel("Acoustic Pressure p' (Pa)", fontsize=11)
ax.set_title("FWH Acoustic Pressure — Square Cylinder (Mach 0.1, Re 22000)\n[linear drift removed]",
             fontsize=12, fontweight='bold')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

ax2 = axes[1]
ax2.set_xlim(-12, 12)
ax2.set_ylim(-12, 12)
ax2.set_aspect('equal')
ax2.add_patch(plt.Rectangle((-0.5, -0.5), 1, 1, color='#1F3864', zorder=5))
obs_x = [0, 10, 0, -10]
obs_y = [10, 0, -10, 0]
for i in range(4):
    ax2.plot(obs_x[i], obs_y[i], 'o', color=colors[i], markersize=12, zorder=5)
    ax2.annotate(f'Obs {i}', (obs_x[i], obs_y[i]),
                 textcoords='offset points', xytext=(8, 5), fontsize=9, color=colors[i])
    ax2.plot([0, obs_x[i]], [0, obs_y[i]], '--', color=colors[i], alpha=0.4)
ax2.set_title('Observer Locations (10 chord lengths from cylinder)', fontsize=11)
ax2.set_xlabel('x/D'); ax2.set_ylabel('y/D')
ax2.grid(True, alpha=0.2)

plt.tight_layout()
outpath = '/home/riddhi/fea_learning/results/fwh_square_cylinder/fwh_observer_noise_detrended.png'
import os; os.makedirs(os.path.dirname(outpath), exist_ok=True)
plt.savefig(outpath, dpi=150, bbox_inches='tight')
print(f"Saved: {outpath}")
