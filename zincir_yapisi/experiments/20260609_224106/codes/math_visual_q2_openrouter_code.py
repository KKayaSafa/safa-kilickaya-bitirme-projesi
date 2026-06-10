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

fig, ax = plt.subplots(figsize=(10, 10))

# Terazi tabanı
ax.add_patch(patches.Rectangle((0.2, 0.2), 0.6, 0.05, color='gray'))

# Terazi direği
ax.add_patch(patches.Rectangle((0.48, 0.25), 0.04, 0.4, color='gray'))

# Terazi kolu
ax.add_patch(patches.Rectangle((0.2, 0.63), 0.6, 0.02, color='darkgray'))

# Sol kefe ipi
ax.plot([0.3, 0.3], [0.63, 0.5], color='black', linestyle='-')
ax.plot([0.35, 0.35], [0.63, 0.5], color='black', linestyle='-')

# Sol kefe
ax.add_patch(patches.Rectangle((0.28, 0.45), 0.1, 0.05, color='lightgray'))

# Sağ kefe ipi
ax.plot([0.65, 0.65], [0.63, 0.5], color='black', linestyle='-')
ax.plot([0.7, 0.7], [0.63, 0.5], color='black', linestyle='-')

# Sağ kefe
ax.add_patch(patches.Rectangle((0.63, 0.45), 0.1, 0.05, color='lightgray'))

# Sol ağırlık
ax.add_patch(patches.Circle((0.315, 0.475), 0.03, color='darkred'))
ax.text(0.315, 0.475, '$3^2$', color='white', ha='center', va='center', fontsize=16)

# Sağ ağırlık
ax.add_patch(patches.Circle((0.665, 0.475), 0.03, color='darkblue'))
ax.text(0.665, 0.475, '$9^x$', color='white', ha='center', va='center', fontsize=16)

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_aspect('equal')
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
