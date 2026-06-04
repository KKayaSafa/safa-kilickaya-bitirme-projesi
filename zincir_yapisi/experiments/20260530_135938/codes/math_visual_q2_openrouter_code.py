from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
mpl.rcParams['text.usetex'] = False
mpl.rcParams['font.family'] = 'DejaVu Sans'
OUTPUT_PATH = 'C:\\Users\\Truva\\Desktop\\math_rag_ft_project\\math_rag_ft_project\\outputs\\diffusion\\openrouter_code\\math_visual_q2_openrouter_code.png'
Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)

import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Verilen değerler ve renkler
labels = [r'$2^{-2}$', r'$3^{-1}$', r'$(1/2)^{-1}$', r'$5^0$', r'$10^{-1}$']
colors = ['#FF9999', '#99FF99', '#9999FF', '#FFFF99', '#FF99FF'] # Açık renkler

# Figür ve eksen oluşturma
fig, ax = plt.subplots(figsize=(10, 10))
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off') # Eksenleri gizle

# Kutuların konumları ve boyutları
box_width = 1.5
box_height = 1.5
start_x = 1.5
start_y = 4.25
padding = 0.5

for i, label_text in enumerate(labels):
    x = start_x + i * (box_width + padding)
    y = start_y
    
    # Kutu çizimi
    rect = patches.Rectangle((x, y), box_width, box_height, 
                             facecolor=colors[i], edgecolor='black', linewidth=1.5)
    ax.add_patch(rect)
    
    # Etiket ekleme
    ax.text(x + box_width / 2, y + box_height / 2, label_text, 
            ha='center', va='center', fontsize=20, color='black')

# Görseli kaydet
fig.savefig(OUTPUT_PATH, dpi=160, bbox_inches="tight")

try:
    from pathlib import Path as _Path
    if (not _Path(OUTPUT_PATH).exists()) or _Path(OUTPUT_PATH).stat().st_size <= 0:
        import matplotlib.pyplot as plt
        _fig = plt.gcf()
        _fig.savefig(OUTPUT_PATH, dpi=160, bbox_inches='tight')
except Exception as _auto_save_error:
    raise RuntimeError(f'Otomatik görsel kaydetme başarısız: {_auto_save_error}')
