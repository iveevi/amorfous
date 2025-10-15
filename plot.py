import os
import seaborn as sns
import matplotlib.pyplot as plt

os.makedirs('plots', exist_ok=True)

sns.set_theme()
sns.set_palette('pastel')

plt.rcParams.update({
    'text.usetex': True,
    'font.family': 'sans-serif',
    'text.latex.preamble': r'\usepackage{libertine}',
})