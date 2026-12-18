"""Reproduce appendix curves from the saved rank-sweep CSV histories."""
from pathlib import Path
import csv
import argparse
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/lora-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

parser = argparse.ArgumentParser()
parser.add_argument('--runs-dir', type=Path, default=Path('/Users/candyliu/Downloads/workspace/lora_llama32_1b'))
parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent)
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
sweeps = [
 ('rank-sweep-100pct-b16-e5-20261210T175432340208Z', [4,8,16], 'Five-epoch sweep', 5),
 ('rank-sweep-100pct-b16-e20-p2-20261211T003539540898Z', [8,16], 'Fresh runs: up to 20 epochs, early stopping', 16),
]
colors = {4:'#777777', 8:'#0072B2', 16:'#D55E00'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
# Focus the appendix figure on validation; plot training separately.
export=[]
for split, basename in [('validation', 'lora_rank_learning_curves'), ('train', 'lora_rank_training_curves')]:
 fig, axes = plt.subplots(2,2,figsize=(9,6))
 for row,(folder,ranks,title,xmax) in enumerate(sweeps):
  d=args.runs_dir/folder
  summary={int(r['rank']):r for r in csv.DictReader((d/'sweep_results.csv').open())}
  for rank in ranks:
   history=list(csv.DictReader((d/f'training-rank-{rank}'/'history.csv').open()))
   if split=='validation':
    export.extend(dict(sweep=folder,rank=rank,**r) for r in history)
   # Show the later phase of the longer runs, explicitly labeled in titles.
   shown=[r for r in history if row==0 or int(r['epoch'])>=5]
   epochs=[int(r['epoch']) for r in shown]
   best=int(summary[rank]['best_epoch'])
   for col,metric in enumerate(['loss','accuracy']):
    ax=axes[row,col]
    vals=[float(r[f'{split}_{metric}'])*(100 if metric=='accuracy' else 1) for r in shown]
    style={4:('-', 's'),8:('--','o'),16:(':','^')}[rank]
    ax.plot(epochs,vals,ls=style[0],marker=style[1],ms=3.5,color=colors[rank],lw=1.5,label=f'Rank {rank}')
    if split=='validation' and best in epochs:
     k=epochs.index(best)
     ax.plot(best,vals[k],marker='o',ms=8,mfc='white',mec=colors[rank],mew=1.7,zorder=5)
    ax.set_xlim((.8 if row==0 else 4.7),xmax+.35)
    ax.set_xticks(range(1,6) if row==0 else range(5,17))
    ax.grid(alpha=.2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Cross-entropy' if col==0 else 'Accuracy (%)')
    heading='Five-epoch sweep' if row==0 else 'Longer runs: epochs 5 onward'
    ax.set_title(f'({"abcd"[row*2+col]}) {heading}',fontsize=10,pad=9)
  # Independent, clearly labeled ranges reveal the small rank differences.
  if split=='validation':
   axes[row,0].set_ylim((.935,1.07) if row==0 else (.93,1.20))
   axes[row,1].set_ylim((54,65) if row==0 else (62,67.3))
  else:
   axes[row,0].set_ylim((.65,1.14) if row==0 else (.34,.70))
   axes[row,1].set_ylim((50,76) if row==0 else (73,89))
 handles=[Line2D([0],[0],color=colors[r],ls={4:'-',8:'--',16:':'}[r],marker={4:'s',8:'o',16:'^'}[r],ms=4,label=f'Rank {r}') for r in [4,8,16]]
 if split=='validation':
  handles.append(Line2D([0],[0],color='#333333',lw=0,marker='o',mfc='white',ms=7,label='Selected checkpoint'))
 fig.suptitle(f'LoRA rank sensitivity: {split} metrics',fontsize=12,y=.99)
 fig.legend(handles=handles,loc='lower center',ncol=len(handles),frameon=False,bbox_to_anchor=(.5,.005))
 fig.tight_layout(rect=(0,.065,1,.965),h_pad=2)
 for ext in ['pdf','png']:
  fig.savefig(args.output_dir/f'{basename}.{ext}',dpi=300,bbox_inches='tight')
 plt.close(fig)
with (args.output_dir/'lora_rank_learning_curves.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(export[0]));w.writeheader();w.writerows(export)
print(f'Saved validation and training figures to {args.output_dir}')
