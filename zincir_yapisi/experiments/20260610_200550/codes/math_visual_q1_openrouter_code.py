from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
mpl.rcParams['text.usetex'] = False
mpl.rcParams['font.family'] = 'DejaVu Sans'
OUTPUT_PATH = 'C:\\Users\\Truva\\Desktop\\math_rag_ft_project\\math_rag_ft_project\\outputs\\diffusion\\openrouter_code\\math_visual_q1_openrouter_code.png'
Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)

import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(10, 3))

cards = ["$2^3$", "$2^4$", "$2^{-1}$", "$2^{-2}$"]

for i, card_text in enumerate(cards):
    # Kartın sol kenarını belirle
    left_edge = i * 2.5
    
    # Kartı çiz
    rect = plt.Rectangle((left_edge, 0.5), 2, 2, 
                         facecolor='white', edgecolor='black', linewidth=1.5)
    ax.add_patch(rect)
    
    # Kartın üzerindeki metni ekle
    ax.text(left_edge + 1, 1.5, card_text, 
            ha='center', va='center', fontsize=24, color='black')

ax.set_xlim(-0.5, len(cards) * 2.5)
ax.set_ylim(0, 3)
ax.set_aspect('equal')
ax.axis('off')

fig.patch.set_facecolor('white')

plt.savefig(OUTPUT_PATH, dpi=160, bbox_inches="tight")

try:
    from pathlib import Path as _Path
    if (not _Path(OUTPUT_PATH).exists()) or _Path(OUTPUT_PATH).stat().st_size <= 0:
        import matplotlib.pyplot as plt
        _fig = plt.gcf()
        _fig.savefig(OUTPUT_PATH, dpi=160, bbox_inches='tight')
except Exception as _auto_save_error:
    raise RuntimeError(f'Otomatik görsel kaydetme başarısız: {_auto_save_error}')
