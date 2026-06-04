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

# Gezegen
planet_circle = patches.Circle((0.25, 0.75), 0.1, color='skyblue', ec='black', lw=1)
ax.add_patch(planet_circle)
ax.text(0.25, 0.75, r'$10^9$', ha='center', va='center', fontsize=14, color='black')
ax.text(0.25, 0.62, 'Gezegen', ha='center', va='top', fontsize=12, color='black')

# Virüs
virus_circle = patches.Circle((0.75, 0.75), 0.03, color='lightgreen', ec='black', lw=1)
ax.add_patch(virus_circle)
ax.text(0.75, 0.75, r'$10^{-6}$', ha='center', va='center', fontsize=10, color='black')
ax.text(0.75, 0.62, 'Virüs', ha='center', va='top', fontsize=12, color='black')

# Molekül
molecule_circle = patches.Circle((0.25, 0.25), 0.05, color='salmon', ec='black', lw=1)
ax.add_patch(molecule_circle)
ax.text(0.25, 0.25, r'$10^2$', ha='center', va='center', fontsize=12, color='black')
ax.text(0.25, 0.12, 'Molekül', ha='center', va='top', fontsize=12, color='black')

# Galaksi
galaxy_circle = patches.Circle((0.75, 0.25), 0.15, color='mediumpurple', ec='black', lw=1)
ax.add_patch(galaxy_circle)
ax.text(0.75, 0.25, r'$10^{24}$', ha='center', va='center', fontsize=16, color='black')
ax.text(0.75, 0.12, 'Galaksi', ha='center', va='top', fontsize=12, color='black')

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_aspect('equal', adjustable='box')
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
