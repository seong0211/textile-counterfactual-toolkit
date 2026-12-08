import argparse
from .io import load_config, ARCHITECTURES, CONDITIONS

def main():
    parser=argparse.ArgumentParser(description='Counterfactual textile-image research toolkit')
    commands=parser.add_subparsers(dest='command',required=True)
    for name in ['generate','evaluate','run','train']:
        p=commands.add_parser(name)
        p.add_argument('--config',required=True)
        p.add_argument('--output',required=True)
        if name=='train':
            p.add_argument('--classifier',choices=ARCHITECTURES,required=True)
            p.add_argument('--target',type=int,required=True)
            p.add_argument('--condition',choices=list(CONDITIONS),default='Reference')
            p.add_argument('--seed',type=int,default=42)
            p.add_argument('--max-epochs',type=int)
    for name in ['summarize','visualize']:
        p=commands.add_parser(name);p.add_argument('--output',required=True)
    args=parser.parse_args()
    if hasattr(args,'config'):config=load_config(args.config)
    if args.command=='train':
        from .training import train
        train(config,args.output,args.classifier,args.target,args.condition,args.seed,args.max_epochs)
    if args.command in ['run','generate']:
        from .pipeline import generate
        print('Generated cases:',generate(config,args.output))
    if args.command in ['run','evaluate']:
        from .pipeline import evaluate
        print('Evaluations:',evaluate(config,args.output))
    if args.command in ['run','summarize']:
        from .reporting import summarize
        print('Tables:',summarize(args.output))
    if args.command in ['run','visualize']:
        from .visualization import visualize
        print('Figures:',visualize(args.output))

if __name__=='__main__':
    main()
