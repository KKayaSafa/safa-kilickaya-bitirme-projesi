from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
mpl.rcParams['text.usetex'] = False
mpl.rcParams['font.family'] = 'DejaVu Sans'
OUTPUT_PATH = 'C:\\Users\\Truva\\Desktop\\math_rag_ft_project\\math_rag_ft_project\\outputs\\diffusion\\openrouter_code\\math_visual_q2_openrouter_code.png'
Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)

import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(10, 10))

ax.text(0.5, 0.8, 'Kum Taneleri', fontsize=24, ha='center', va='center')
ax.text(0.5, 0.7, '800...0 (64 basamaklı)', fontsize=20, ha='center', va='center')

ax.text(0.5, 0.5, 'Yıldız Sayısı', fontsize=24, ha='center', va='center')
ax.text(0.5, 0.4, '10...0 (23 basamaklı)', fontsize=20, ha='center', va='center')

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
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
