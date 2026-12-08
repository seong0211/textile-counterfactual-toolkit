"""Write a job list; never starts training."""
import argparse
import csv
from pathlib import Path
from textile_cf.io import ARCHITECTURES, CONDITIONS

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--base-seed',type=int,default=42)
    args=p.parse_args();rows=[]
    for condition in CONDITIONS:
        for model_index,name in enumerate(ARCHITECTURES):
            for target in range(1,11):
                for trial in range(1,6 if condition=='Reference' else 2):
                    rows.append(dict(condition=condition,classifier=name,target=target,trial=trial,
                                     seed=args.base_seed+model_index*10000+target*100+trial,
                                     output=f'runs/{condition}_{name}_target{target:02d}_trial{trial}'))
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(f'{len(rows)} planned jobs (150 Reference, 120 ablation); no training launched.')

if __name__=='__main__':main()
