from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
mpl.rcParams['text.usetex'] = False
mpl.rcParams['font.family'] = 'DejaVu Sans'
OUTPUT_PATH = 'C:\\Users\\Truva\\Desktop\\math_rag_ft_project\\math_rag_ft_project\\outputs\\diffusion\\openrouter_code\\math_visual_q1_openrouter_code.png'
Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)

import matplotlib.pyplot as plt
import random

# Rastgele matematiksel ifadeler ve semboller
operations = ['+', '-', '*', '/']
expressions = [
    '2 + 3',
    '5 - 1',
    '4 * 2',
    '10 / 2',
    '7 + 8',
    '9 - 3',
    '6 * 5',
    '12 / 4'
]

# Görsel ayarları
fig, ax = plt.subplots(figsize=(10, 10))
ax.set_facecolor('#D3D3D3') # Gri zemin
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off')

# Her aşama için dikdörtgen ve etiketler
stage_width = 2.5
stage_height = 4
stage_spacing = 0.5

for i in range(3):
    x_start = 1 + i * (stage_width + stage_spacing)
    y_start = 3

    # Aşama dikdörtgeni
    rect = plt.Rectangle((x_start, y_start), stage_width, stage_height, 
                         facecolor='white', edgecolor='black', linewidth=2)
    ax.add_patch(rect)

    # Aşama etiketi
    ax.text(x_start + stage_width / 2, y_start + stage_height + 0.5, f'Aşama {i+1}', 
            ha='center', va='center', fontsize=14, fontweight='bold')

    # Rastgele işlem sembolü
    op_symbol = random.choice(operations)
    ax.text(x_start + stage_width / 2, y_start + stage_height * 0.75, op_symbol, 
            ha='center', va='center', fontsize=24, fontweight='bold', color='blue')

    # Rastgele matematiksel ifade
    math_expr = random.choice(expressions)
    ax.text(x_start + stage_width / 2, y_start + stage_height * 0.25, math_expr, 
            ha='center', va='center', fontsize=16, color='green')

    # Bağlantı okları (son aşama hariç)
    if i < 2:
        arrow_start_x = x_start + stage_width
        arrow_end_x = x_start + stage_width + stage_spacing
        arrow_y = y_start + stage_height / 2
        ax.annotate('', xy=(arrow_end_x, arrow_y), xytext=(arrow_start_x, arrow_y),
                    arrowprops=dict(facecolor='black', shrink=0.05, width=2, headwidth=8))

# Görseli kaydet
plt.savefig(OUTPUT_PATH, dpi=160, bbox_inches="tight")

try:
    from pathlib import Path as _Path
    if (not _Path(OUTPUT_PATH).exists()) or _Path(OUTPUT_PATH).stat().st_size <= 0:
        import matplotlib.pyplot as plt
        _fig = plt.gcf()
        _fig.savefig(OUTPUT_PATH, dpi=160, bbox_inches='tight')
except Exception as _auto_save_error:
    raise RuntimeError(f'Otomatik görsel kaydetme başarısız: {_auto_save_error}')
