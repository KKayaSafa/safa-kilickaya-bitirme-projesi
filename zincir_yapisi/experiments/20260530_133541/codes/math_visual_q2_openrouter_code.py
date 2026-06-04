from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
mpl.rcParams['text.usetex'] = False
mpl.rcParams['font.family'] = 'DejaVu Sans'
OUTPUT_PATH = 'C:\\Users\\Truva\\Desktop\\math_rag_ft_project\\math_rag_ft_project\\outputs\\diffusion\\openrouter_code\\math_visual_q2_openrouter_code.png'
Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)

import matplotlib.pyplot as plt
import numpy as np

# Termometre çizim fonksiyonu
def draw_thermometer(ax, x_pos, value, label, color='red'):
    ax.plot([x_pos, x_pos], [0, 100], color='gray', linewidth=3) # Termometre gövdesi
    ax.plot([x_pos - 2, x_pos + 2], [0, 0], color='gray', linewidth=2) # Alt çizgi
    ax.plot([x_pos - 2, x_pos + 2], [100, 100], color='gray', linewidth=2) # Üst çizgi

    # Cıva sütunu
    fill_height = (value + 20) * (100 / 100) # -20'den 80'e kadar bir aralık için ölçekleme
    fill_height = max(0, min(100, fill_height)) # 0-100 aralığında tut
    ax.fill_between([x_pos - 1.5, x_pos + 1.5], 0, fill_height, color=color)

    # Cıva haznesi
    circle = plt.Circle((x_pos, 0), 3, color=color, zorder=5)
    ax.add_artist(circle)

    # Derece işaretleri
    for i in range(0, 101, 10):
        ax.plot([x_pos - 1, x_pos + 1], [i, i], color='gray', linewidth=1)

    # Değer etiketi
    ax.text(x_pos, fill_height + 5, f'{value}°C', ha='center', va='bottom', fontsize=14, color='black')
    ax.text(x_pos, 110, label, ha='center', va='bottom', fontsize=16, color='black')


fig, ax = plt.subplots(figsize=(8, 8))
ax.set_facecolor('white')

# Hava Sıcaklığı
air_temp = 2**3  # 8
draw_thermometer(ax, 25, air_temp, 'Hava Sıcaklığı', color='orange')

# Su Sıcaklığı
water_temp = (-2)**4  # 16
draw_thermometer(ax, 75, water_temp, 'Su Sıcaklığı', color='blue')

ax.set_xlim(0, 100)
ax.set_ylim(-10, 130)
ax.axis('off')

plt.tight_layout()
fig.savefig(OUTPUT_PATH, dpi=160, bbox_inches="tight")

try:
    from pathlib import Path as _Path
    if (not _Path(OUTPUT_PATH).exists()) or _Path(OUTPUT_PATH).stat().st_size <= 0:
        import matplotlib.pyplot as plt
        _fig = plt.gcf()
        _fig.savefig(OUTPUT_PATH, dpi=160, bbox_inches='tight')
except Exception as _auto_save_error:
    raise RuntimeError(f'Otomatik görsel kaydetme başarısız: {_auto_save_error}')
