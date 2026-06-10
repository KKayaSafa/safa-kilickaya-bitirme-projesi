from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
mpl.rcParams['text.usetex'] = False
mpl.rcParams['font.family'] = 'DejaVu Sans'
OUTPUT_PATH = 'C:\\Users\\Truva\\Desktop\\math_rag_ft_project\\math_rag_ft_project\\outputs\\diffusion\\openrouter_code\\math_visual_q1_openrouter_code.png'
Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)

import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8, 8), facecolor='white')

expressions = [
    r'$2^3$',
    r'$2^4$',
    r'$\left(\frac{1}{2}\right)^2$',
    r'$\left(\frac{1}{2}\right)^{-3}$',
    r'$(-2)^3$',
    r'$(-2)^4$'
]

y_positions = [0.85, 0.7, 0.55, 0.4, 0.25, 0.1]

for i, expr in enumerate(expressions):
    ax.text(0.5, y_positions[i], expr, fontsize=30, ha='center', va='center', color='black')

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis('off')

fig.savefig(OUTPUT_PATH, dpi=160, bbox_inches="tight")

try:
    from pathlib import Path as _Path
    if (not _Path(OUTPUT_PATH).exists()) or _Path(OUTPUT_PATH).stat().st_size <= 0:
        import matplotlib.pyplot as plt
        _fig = plt.gcf()
        _fig.savefig(OUTPUT_PATH, dpi=160, bbox_inches='tight')
except Exception as _auto_save_error:
    raise RuntimeError(f'Otomatik görsel kaydetme başarısız: {_auto_save_error}')
