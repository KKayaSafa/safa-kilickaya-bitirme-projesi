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

# OUTPUT_PATH will be provided by the system
# For local testing, you can define it:
# OUTPUT_PATH = 'math_visual.png'

fig, ax = plt.subplots(2, 2, figsize=(10, 10))
fig.patch.set_facecolor('white')

shapes = ['Küre', 'Piramit', 'Kutu', 'Silindir']
weights = [2, 4, 8, 16]

def draw_scale(ax, x_offset, y_offset, shape_name, weight_value):
    # Scale base
    ax.add_patch(patches.Rectangle((x_offset + 0.1, y_offset + 0.1), 0.8, 0.05, color='gray'))
    # Scale stand
    ax.add_patch(patches.Rectangle((x_offset + 0.45, y_offset + 0.15), 0.1, 0.2, color='gray'))
    # Scale arms
    ax.add_patch(patches.Rectangle((x_offset + 0.05, y_offset + 0.35), 0.9, 0.02, color='black'))

    # Left pan
    ax.add_patch(patches.Rectangle((x_offset + 0.1, y_offset + 0.25), 0.2, 0.1, color='lightgray'))
    # Right pan
    ax.add_patch(patches.Rectangle((x_offset + 0.7, y_offset + 0.25), 0.2, 0.1, color='lightgray'))

    # Draw shape on left pan
    if shape_name == 'Küre':
        ax.add_patch(patches.Circle((x_offset + 0.2, y_offset + 0.3), 0.05, color='blue'))
    elif shape_name == 'Piramit':
        ax.plot([x_offset + 0.15, x_offset + 0.25, x_offset + 0.2, x_offset + 0.15], 
                [y_offset + 0.3, y_offset + 0.3, y_offset + 0.35, y_offset + 0.3], color='green')
        ax.fill([x_offset + 0.15, x_offset + 0.25, x_offset + 0.2], 
                [y_offset + 0.3, y_offset + 0.3, y_offset + 0.35], color='green', alpha=0.7)
    elif shape_name == 'Kutu':
        ax.add_patch(patches.Rectangle((x_offset + 0.15, y_offset + 0.28), 0.1, 0.07, color='red'))
    elif shape_name == 'Silindir':
        ax.add_patch(patches.Ellipse((x_offset + 0.2, y_offset + 0.3), 0.1, 0.04, color='purple'))
        ax.add_patch(patches.Rectangle((x_offset + 0.15, y_offset + 0.28), 0.1, 0.04, color='purple'))

    # Display weight on right pan
    ax.text(x_offset + 0.8, y_offset + 0.3, f'{weight_value}', 
            fontsize=20, ha='center', va='center', weight='bold')
    
    # Display shape name and weight below the scale
    ax.text(x_offset + 0.5, y_offset + 0.05, f'{shape_name}: {weight_value} birim', 
            fontsize=16, ha='center', va='top', color='black')


for i in range(2):
    for j in range(2):
        idx = i * 2 + j
        current_ax = ax[i, j]
        current_ax.set_xlim(0, 1)
        current_ax.set_ylim(0, 1)
        current_ax.axis('off')
        draw_scale(current_ax, 0, 0, shapes[idx], weights[idx])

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
