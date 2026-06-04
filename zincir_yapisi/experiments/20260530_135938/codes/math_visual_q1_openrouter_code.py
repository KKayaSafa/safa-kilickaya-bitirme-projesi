from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
mpl.rcParams['text.usetex'] = False
mpl.rcParams['font.family'] = 'DejaVu Sans'
OUTPUT_PATH = 'C:\\Users\\Truva\\Desktop\\math_rag_ft_project\\math_rag_ft_project\\outputs\\diffusion\\openrouter_code\\math_visual_q1_openrouter_code.png'
Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)

import matplotlib.pyplot as plt
import numpy as np

# OUTPUT_PATH will be provided by the system.
# Do not modify OUTPUT_PATH.

fig, ax = plt.subplots(figsize=(10, 10), facecolor='white')
ax.set_aspect('equal', adjustable='box')
ax.set_facecolor('white')

# Hide axes
ax.axis('off')

# Triangle 1: Area = 4
# Base = 4, Height = 2
x1 = np.array([0, 4, 2, 0])
y1 = np.array([0, 0, 2, 0])
ax.plot(x1, y1, color='blue', linewidth=2)
ax.fill(x1, y1, color='lightblue', alpha=0.7)
ax.text(2, 2.5, 'Alan: 4', ha='center', va='bottom', fontsize=12)

# Triangle 2: Area = 9
# Base = 6, Height = 3
x2 = np.array([6, 12, 9, 6])
y2 = np.array([0, 0, 3, 0])
ax.plot(x2, y2, color='green', linewidth=2)
ax.fill(x2, y2, color='lightgreen', alpha=0.7)
ax.text(9, 3.5, 'Alan: 9', ha='center', va='bottom', fontsize=12)

# Triangle 3: Area = 16
# Base = 8, Height = 4
x3 = np.array([0, 8, 4, 0])
y3 = np.array([5, 5, 9, 5])
ax.plot(x3, y3, color='red', linewidth=2)
ax.fill(x3, y3, color='salmon', alpha=0.7)
ax.text(4, 9.5, 'Alan: 16', ha='center', va='bottom', fontsize=12)

plt.xlim(-1, 13)
plt.ylim(-1, 10)

fig.savefig(OUTPUT_PATH, dpi=160, bbox_inches="tight")

try:
    from pathlib import Path as _Path
    if (not _Path(OUTPUT_PATH).exists()) or _Path(OUTPUT_PATH).stat().st_size <= 0:
        import matplotlib.pyplot as plt
        _fig = plt.gcf()
        _fig.savefig(OUTPUT_PATH, dpi=160, bbox_inches='tight')
except Exception as _auto_save_error:
    raise RuntimeError(f'Otomatik görsel kaydetme başarısız: {_auto_save_error}')
