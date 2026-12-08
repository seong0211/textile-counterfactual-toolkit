"""Publication-friendly matrices and failure-distribution plots."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap
from .io import ARCHITECTURES, CLASS_NAMES

def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def visualize(output):
    output = Path(output)
    records = read_csv(output/'tables/cross_by_class.csv')
    records += [dict(r, target='0') for r in read_csv(output/'tables/cross_overall.csv')]
    dest = output/'figures'
    dest.mkdir(exist_ok=False)
    cmap = LinearSegmentedColormap.from_list('readable_gray', ['#f5f5f5','#aaaaaa'])
    for condition in sorted({r['condition'] for r in records}):
        folder = dest/condition
        folder.mkdir()
        for target in sorted({int(r['target']) for r in records if r['condition']==condition}):
            rows = [r for r in records if r['condition']==condition and int(r['target'])==target]
            matrix = np.full((3,3),np.nan)
            labels = {}
            for r in rows:
                i,j=ARCHITECTURES.index(r['guiding_classifier']),ARCHITECTURES.index(r['evaluation_classifier'])
                matrix[i,j]=float(r['target_rate_percent'])
                labels[i,j]=f"{r['target_hits']}/{r['n']}\n({matrix[i,j]:.2f}%)"
            fig,ax=plt.subplots(figsize=(5.5,4.5))
            im=ax.imshow(matrix,cmap=cmap,vmin=0,vmax=100)
            for i in range(3):
                for j in range(3):
                    ax.text(j,i,labels.get((i,j),'—'),ha='center',va='center',color='black',fontsize=12)
            ax.set_xticks(range(3),['C','R','E']); ax.set_yticks(range(3),['C','R','E'])
            ax.set_xlabel('Evaluation classifier'); ax.set_ylabel('Guiding classifier')
            ax.set_title(CLASS_NAMES[target] if target else 'Overall')
            ax.set_xticks(np.arange(-.5,3,1),minor=True);ax.set_yticks(np.arange(-.5,3,1),minor=True)
            ax.grid(which='minor',color='white',linewidth=1);ax.tick_params(which='minor',length=0)
            fig.colorbar(im,ax=ax,label='Target prediction rate (%)',ticks=[0,25,50,75,100])
            fig.text(.5,.015,'C: ConvNeXt-Tiny   R: ResNet50   E: EfficientNetV2-S',ha='center',fontsize=8)
            fig.tight_layout(rect=(0,.04,1,1))
            for suffix in ['png','svg','pdf']:
                fig.savefig(folder/f'target_{target:02d}.{suffix}',dpi=300)
            plt.close(fig)
    failures=read_csv(output/'tables/failure_summary.csv')
    distributions=read_csv(output/'tables/failure_class_distribution.csv')
    for condition in sorted({r['condition'] for r in failures}):
        folder=dest/condition
        folder.mkdir(exist_ok=True)
        rows=[r for r in failures if r['condition']==condition]
        fig,ax=plt.subplots(figsize=(7,3))
        for i,r in enumerate(rows):
            if not r['normal_percent_of_misses']:
                ax.text(50,i,'No target misses',ha='center');continue
            normal=float(r['normal_percent_of_misses']);other=100-normal
            ax.barh(i,normal,color='#666666',label='Normal' if i==0 else None)
            ax.barh(i,other,left=normal,color='#dddddd',label='Other defect' if i==0 else None)
            if normal>4: ax.text(normal/2,i,f'{normal:.2f}%',ha='center',va='center',color='white')
            if other>4: ax.text(normal+other/2,i,f'{other:.2f}%',ha='center',va='center')
        ax.set_yticks(range(len(rows)),[r['evaluation_classifier'] for r in rows])
        ax.set_xlim(0,100);ax.set_xlabel('Share of target-class misses (%)');ax.invert_yaxis()
        ax.legend(handles=[Patch(color='#666666',label='Normal'),Patch(color='#dddddd',label='Other defect')],loc='upper center',bbox_to_anchor=(.5,1.2),ncol=2)
        fig.tight_layout()
        for suffix in ['png','svg','pdf']:fig.savefig(folder/f'normal_other.{suffix}',dpi=300)
        plt.close(fig)
        fig,axes=plt.subplots(1,len(rows),figsize=(5*len(rows),4),squeeze=False)
        for ax,r in zip(axes.flat,rows):
            d=[v for v in distributions if v['condition']==condition and v['evaluation_classifier']==r['evaluation_classifier'] and int(v['predicted_class'])>0]
            d.sort(key=lambda v:int(v['count']),reverse=True)
            counts=[int(v['count']) for v in d]
            if not sum(counts):
                ax.text(.5,.5,'No other-defect predictions',ha='center');ax.axis('off');continue
            values=counts[:2]+[sum(counts[2:])]
            names=[v['class_name'] for v in d[:2]]+['Others']
            wedges,_=ax.pie(values,colors=['#777777','#b6c9ca','#dedede'],wedgeprops={'edgecolor':'white'})
            ax.legend(wedges,[f'{n}: {100*v/sum(values):.2f}%' for n,v in zip(names,values)],loc='lower center',bbox_to_anchor=(.5,-.2))
            ax.set_title(r['evaluation_classifier'])
        fig.tight_layout()
        for suffix in ['png','svg','pdf']:fig.savefig(folder/f'other_defect_distribution.{suffix}',dpi=300,bbox_inches='tight')
        plt.close(fig)
    return dest
