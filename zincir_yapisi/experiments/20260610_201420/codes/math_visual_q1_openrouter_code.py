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
ax.set_aspect('equal')
ax.set_facecolor('white')

# Kutuların boyutları ve konumları
box_width = 0.2
box_height = 0.1
box_y_start = 0.7
box_spacing = 0.05

# Kutuların metinleri
box_texts = ['2 üssü 3', '2 üssü 4', '2 üssü 5', '2 üssü 6']

# Kutuları çiz ve metinleri ekle
boxes = []
for i, text in enumerate(box_texts):
    x = 0.2
    y = box_y_start - i * (box_height + box_spacing)
    rect = patches.Rectangle((x, y), box_width, box_height, linewidth=1.5, edgecolor='black', facecolor='lightgray')
    ax.add_patch(rect)
    ax.text(x + box_width / 2, y + box_height / 2, text, ha='center', va='center', fontsize=14, weight='bold')
    boxes.append((x + box_width, y + box_height / 2)) # Okun çıkış noktası (sağ orta)

# Çarpım alanı
product_box_x = 0.65
product_box_y = 0.45
product_box_width = 0.2
product_box_height = 0.15
product_rect = patches.Rectangle((product_box_x, product_box_y), product_box_width, product_box_height, linewidth=1.5, edgecolor='black', facecolor='lightblue')
ax.add_patch(product_rect)
ax.text(product_box_x + product_box_width / 2, product_box_y + product_box_height / 2, 'Çarpım', ha='center', va='center', fontsize=16, weight='bold')

# Okları çiz
for box_end_x, box_end_y in boxes:
    # Okun başlangıç noktası (kutunun sağ ortası)
    arrow_start_x = box_end_x
    arrow_start_y = box_end_y

    # Okun bitiş noktası (Çarpım kutusunun sol kenarı, dikeyde ortalanmış)
    arrow_end_x = product_box_x
    arrow_end_y = product_box_y + product_box_height / 2

    ax.annotate('', xy=(arrow_end_x, arrow_end_y), xytext=(arrow_start_x, arrow_start_y),
                arrowprops=dict(facecolor='black', edgecolor='black', shrink=0.05, width=1.5, headwidth=8, headlength=8))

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
