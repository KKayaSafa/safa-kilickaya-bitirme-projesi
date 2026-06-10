from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
mpl.rcParams['text.usetex'] = False
mpl.rcParams['font.family'] = 'DejaVu Sans'
OUTPUT_PATH = 'C:\\Users\\Truva\\Desktop\\math_rag_ft_project\\math_rag_ft_project\\outputs\\diffusion\\openrouter_code\\math_visual_q1_openrouter_code.png'
Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)

import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(10, 4))

cards_data = [
    "$2^3$",
    "$2^4$",
    "$2^{-2}$",
    "$2^5$"
]

card_width = 0.2
card_height = 0.6
card_spacing = 0.05

start_x = 0.1

for i, text in enumerate(cards_data):
    x = start_x + i * (card_width + card_spacing)
    y = 0.2

    # Kartın dikdörtgeni
    rect = plt.Rectangle((x, y), card_width, card_height, 
                         facecolor='white', edgecolor='black', linewidth=2, 
                         transform=ax.transAxes, zorder=1)
    ax.add_patch(rect)

    # Kartın üzerindeki metin
    ax.text(x + card_width / 2, y + card_height / 2, text, 
            fontsize=30, ha='center', va='center', 
            transform=ax.transAxes, zorder=2)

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
