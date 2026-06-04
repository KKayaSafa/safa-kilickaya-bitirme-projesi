from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
mpl.rcParams['text.usetex'] = False
mpl.rcParams['font.family'] = 'DejaVu Sans'
OUTPUT_PATH = 'C:\\Users\\Truva\\Desktop\\math_rag_ft_project\\math_rag_ft_project\\outputs\\diffusion\\openrouter_code\\math_visual_q1_openrouter_code.png'
Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)

import matplotlib.pyplot as plt
import matplotlib.patches as patches

fig, ax = plt.subplots(figsize=(10, 10))

# Set white background
fig.patch.set_facecolor('white')
ax.set_facecolor('white')

# Hide axes
ax.set_xticks([])
ax.set_yticks([])
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_visible(False)
ax.spines['left'].set_visible(False)

# Define triangle vertices for nested sets
# Rational Numbers (Q) - Outermost
q_vertices = [(-0.9, -0.7), (0.9, -0.7), (0, 0.9)]
q_polygon = patches.Polygon(q_vertices, closed=True, edgecolor='blue', facecolor='lightblue', alpha=0.4, linewidth=2)
ax.add_patch(q_polygon)
ax.text(0, 0.8, 'Rasyonel Sayılar (Q)', ha='center', va='bottom', fontsize=14, color='blue')
ax.text(0.6, -0.4, '1/2', ha='center', va='center', fontsize=12, color='blue')
ax.text(-0.6, -0.4, '0.75', ha='center', va='center', fontsize=12, color='blue')

# Integers (Z) - Middle
z_vertices = [(-0.6, -0.4), (0.6, -0.4), (0, 0.6)]
z_polygon = patches.Polygon(z_vertices, closed=True, edgecolor='green', facecolor='lightgreen', alpha=0.6, linewidth=2)
ax.add_patch(z_polygon)
ax.text(0, 0.5, 'Tam Sayılar (Z)', ha='center', va='bottom', fontsize=14, color='green')
ax.text(0.3, -0.1, '-2', ha='center', va='center', fontsize=12, color='green')
ax.text(-0.3, -0.1, '0', ha='center', va='center', fontsize=12, color='green')

# Natural Numbers (N) - Innermost
n_vertices = [(-0.3, -0.1), (0.3, -0.1), (0, 0.3)]
n_polygon = patches.Polygon(n_vertices, closed=True, edgecolor='red', facecolor='salmon', alpha=0.8, linewidth=2)
ax.add_patch(n_polygon)
ax.text(0, 0.2, 'Doğal Sayılar (N)', ha='center', va='bottom', fontsize=14, color='red')
ax.text(0.15, 0.05, '1', ha='center', va='center', fontsize=12, color='red')
ax.text(-0.15, 0.05, '5', ha='center', va='center', fontsize=12, color='red')

ax.set_xlim(-1, 1)
ax.set_ylim(-0.8, 1)
ax.set_aspect('equal', adjustable='box')

fig.savefig(OUTPUT_PATH, dpi=160, bbox_inches="tight")

try:
    from pathlib import Path as _Path
    if (not _Path(OUTPUT_PATH).exists()) or _Path(OUTPUT_PATH).stat().st_size <= 0:
        import matplotlib.pyplot as plt
        _fig = plt.gcf()
        _fig.savefig(OUTPUT_PATH, dpi=160, bbox_inches='tight')
except Exception as _auto_save_error:
    raise RuntimeError(f'Otomatik görsel kaydetme başarısız: {_auto_save_error}')
