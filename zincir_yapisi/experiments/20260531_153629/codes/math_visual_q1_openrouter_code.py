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

# Gerçek Sayılar (R) - En dıştaki kare
real_numbers_rect = patches.Rectangle((0.1, 0.1), 0.8, 0.8, linewidth=2, edgecolor='black', facecolor='none', label='Gerçek Sayılar ($\mathbb{R}$)')
ax.add_patch(real_numbers_rect)
ax.text(0.5, 0.92, 'Gerçek Sayılar ($\mathbb{R}$)', horizontalalignment='center', verticalalignment='center', fontsize=16, fontweight='bold')

# Rasyonel Sayılar (Q) - Ortadaki kare
rational_numbers_rect = patches.Rectangle((0.2, 0.2), 0.6, 0.6, linewidth=2, edgecolor='blue', facecolor='none', label='Rasyonel Sayılar ($\mathbb{Q}$)')
ax.add_patch(rational_numbers_rect)
ax.text(0.5, 0.82, 'Rasyonel Sayılar ($\mathbb{Q}$)', horizontalalignment='center', verticalalignment='center', fontsize=14, color='blue')

# Tam Sayılar (Z) - En içteki kare
integers_rect = patches.Rectangle((0.3, 0.3), 0.4, 0.4, linewidth=2, edgecolor='green', facecolor='none', label='Tam Sayılar ($\mathbb{Z}$)')
ax.add_patch(integers_rect)
ax.text(0.5, 0.72, 'Tam Sayılar ($\mathbb{Z}$)', horizontalalignment='center', verticalalignment='center', fontsize=12, color='green')

# İrrasyonel Sayılar (Q') - Rasyonel dışında, Gerçek içinde
ax.text(0.75, 0.45, 'İrrasyonel Sayılar ($\mathbb{Q}\'$)', horizontalalignment='center', verticalalignment='center', fontsize=12, color='red', rotation=90)
ax.text(0.25, 0.45, 'İrrasyonel Sayılar ($\mathbb{Q}\'$)', horizontalalignment='center', verticalalignment='center', fontsize=12, color='red', rotation=90)
ax.text(0.5, 0.15, 'İrrasyonel Sayılar ($\mathbb{Q}\'$)', horizontalalignment='center', verticalalignment='center', fontsize=12, color='red')

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_aspect('equal', adjustable='box')
ax.axis('off')

plt.savefig(OUTPUT_PATH, dpi=160, bbox_inches="tight")

try:
    from pathlib import Path as _Path
    if (not _Path(OUTPUT_PATH).exists()) or _Path(OUTPUT_PATH).stat().st_size <= 0:
        import matplotlib.pyplot as plt
        _fig = plt.gcf()
        _fig.savefig(OUTPUT_PATH, dpi=160, bbox_inches='tight')
except Exception as _auto_save_error:
    raise RuntimeError(f'Otomatik görsel kaydetme başarısız: {_auto_save_error}')
