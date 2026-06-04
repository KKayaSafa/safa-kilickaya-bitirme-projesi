from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
mpl.rcParams['text.usetex'] = False
mpl.rcParams['font.family'] = 'DejaVu Sans'
OUTPUT_PATH = 'C:\\Users\\Truva\\Desktop\\math_rag_ft_project\\math_rag_ft_project\\outputs\\diffusion\\openrouter_code\\math_visual_q1_openrouter_code.png'
Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)

import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(10, 10), facecolor='white')
ax.set_facecolor('white')

ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off')

def create_box(ax, x, y, title, value, color='lightblue'):
    ax.add_patch(plt.Rectangle((x, y), 4, 1.5, fc=color, ec='black', lw=1.5, zorder=1))
    ax.text(x + 2, y + 1.1, title, ha='center', va='center', fontsize=16, weight='bold', zorder=2)
    ax.text(x + 2, y + 0.4, value, ha='center', va='center', fontsize=14, zorder=2)


create_box(ax, 3, 7.5, "Işık Hızı", "1,08 x 10$^9$ km/saat", color='#ADD8E6')
create_box(ax, 3, 5.5, "İnsan Vücudundaki Atom Sayısı", "7 x 10$^{27}$", color='#90EE90')
create_box(ax, 3, 3.5, "Evrendeki Yıldız Sayısı", "1 x 10$^{22}$", color='#FFB6C1')

fig.savefig(OUTPUT_PATH, dpi=160, bbox_inches="tight")

try:
    from pathlib import Path as _Path
    if (not _Path(OUTPUT_PATH).exists()) or _Path(OUTPUT_PATH).stat().st_size <= 0:
        import matplotlib.pyplot as plt
        _fig = plt.gcf()
        _fig.savefig(OUTPUT_PATH, dpi=160, bbox_inches='tight')
except Exception as _auto_save_error:
    raise RuntimeError(f'Otomatik görsel kaydetme başarısız: {_auto_save_error}')
