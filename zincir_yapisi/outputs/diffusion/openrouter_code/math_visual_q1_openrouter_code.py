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

# Montaj hattı aşamaları için dikdörtgenler
num_stages = 5
stage_width = 0.15
stage_height = 0.2
stage_spacing = 0.05
start_x = 0.1
start_y = 0.5

stage_labels = [
    '1. Parça Seç',
    '2. Vida Sık',
    '3. Kablo Bağla',
    '4. Test Et',
    '5. Paketle'
]

for i in range(num_stages):
    x = start_x + i * (stage_width + stage_spacing)
    rect = patches.Rectangle((x, start_y), stage_width, stage_height, 
                             facecolor='#ADD8E6', edgecolor='black', linewidth=1.5)
    ax.add_patch(rect)
    ax.text(x + stage_width / 2, start_y + stage_height + 0.02, f'{i+1}', 
            ha='center', va='bottom', fontsize=14, fontweight='bold')
    ax.text(x + stage_width / 2, start_y - 0.05, stage_labels[i], 
            ha='center', va='top', fontsize=10)

    # Çalışan karikatürü (basit çöp adam)
    # Kafa
    ax.add_patch(patches.Circle((x + stage_width / 2, start_y + stage_height * 0.75), 0.03, 
                                facecolor='black', edgecolor='black'))
    # Gövde
    ax.plot([x + stage_width / 2, x + stage_width / 2], 
            [start_y + stage_height * 0.65, start_y + stage_height * 0.4], 
            color='black', linewidth=2)
    # Kollar
    ax.plot([x + stage_width / 2 - 0.02, x + stage_width / 2 + 0.02], 
            [start_y + stage_height * 0.55, start_y + stage_height * 0.55], 
            color='black', linewidth=2)
    # Bacaklar
    ax.plot([x + stage_width / 2, x + stage_width / 2 - 0.015], 
            [start_y + stage_height * 0.4, start_y + stage_height * 0.25], 
            color='black', linewidth=2)
    ax.plot([x + stage_width / 2, x + stage_width / 2 + 0.015], 
            [start_y + stage_height * 0.4, start_y + stage_height * 0.25], 
            color='black', linewidth=2)

# Akış okları
for i in range(num_stages - 1):
    x_start_arrow = start_x + (i + 1) * (stage_width + stage_spacing) - stage_spacing / 2
    y_arrow = start_y + stage_height / 2
    ax.annotate('', xy=(x_start_arrow + stage_spacing / 2, y_arrow), 
                xytext=(x_start_arrow - stage_spacing / 2, y_arrow), 
                arrowprops=dict(facecolor='black', shrink=0.05, width=2, headwidth=8))

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_aspect('equal')
ax.axis('off')

plt.title('Ürün Montaj Hattı', fontsize=16, pad=20)

fig.savefig(OUTPUT_PATH, dpi=160, bbox_inches="tight")

try:
    from pathlib import Path as _Path
    if (not _Path(OUTPUT_PATH).exists()) or _Path(OUTPUT_PATH).stat().st_size <= 0:
        import matplotlib.pyplot as plt
        _fig = plt.gcf()
        _fig.savefig(OUTPUT_PATH, dpi=160, bbox_inches='tight')
except Exception as _auto_save_error:
    raise RuntimeError(f'Otomatik görsel kaydetme başarısız: {_auto_save_error}')
