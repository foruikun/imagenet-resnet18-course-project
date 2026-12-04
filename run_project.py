"""Final course entry point: B0 and four actual single-factor comparisons."""
import argparse
import json
import subprocess
from pathlib import Path

from submission.project import (ROOT,EXPERIMENTS,get_experiment,training_command,checked_output_path,
                                verify_recorded_sources,verify_checksum_file,build_summary,evaluate,smoke)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    commands.add_parser('list',help='显示五组已完成实验')
    commands.add_parser('verify',help='核查原始结果与历史来源文件，无需数据或权重')
    report=commands.add_parser('summary',help='根据已归档记录重建总实验表和图表')
    report.add_argument('--figures',action='store_true')
    structure=commands.add_parser('smoke',help='人工图像结构短测，不训练、不报告正式成绩')
    structure.add_argument('--experiment',choices=EXPERIMENTS,required=True)
    for action in ('train','resume'):
        p=commands.add_parser(action,help='调用原训练实现，保留固定配方')
        p.add_argument('--experiment',choices=EXPERIMENTS,required=True)
        p.add_argument('--data',type=Path,required=True)
        p.add_argument('--operator',required=True)
        p.add_argument('--run-dir',type=Path,required=True)
    p=commands.add_parser('evaluate',help='加载已有权重，只执行验证')
    p.add_argument('--experiment',choices=EXPERIMENTS,required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    p.add_argument('--threads',type=int,default=6)
    p.add_argument('--validation-layout',choices=('original','official'),default='original')
    p.add_argument('--smoke-images',type=int,default=0,help='仅迁移短测；输出标记为非正式结果')
    args=parser.parse_args()
    if args.command=='list':
        for row in build_summary():print(f"{row['experiment_id']}: Top-1={row['top1']:.3f}% Top-5={row['top5']:.3f}% owner={row['owner']} reviewer={row['reviewer']}")
    elif args.command=='verify':
        rows=build_summary()
        for row in rows:
            name=row['experiment_id']
            print(name,json.dumps(verify_recorded_sources(name),ensure_ascii=False))
            print(name,'delivery',verify_checksum_file(get_experiment(name)['package']/'SHA256SUMS.txt'))
        print('E4 delivery',verify_checksum_file(ROOT/'data/experiment-worktrees/e4/E4_SHA256SUMS.txt'))
        print('Verified five recorded experiments; no extra ablation runs are claimed.')
    elif args.command=='summary':
        from submission.reporting import generate
        generate(figures=args.figures)
    elif args.command=='smoke':smoke(args.experiment)
    elif args.command=='evaluate':
        if args.threads<1:parser.error('--threads must be positive')
        evaluate(args)
    else:
        out=checked_output_path(args.run_dir,allow_existing_directory=args.command=='resume')
        verify_recorded_sources(args.experiment)
        subprocess.run(training_command(args.experiment,args.command,args.data,args.operator,out),check=True)


if __name__=='__main__':main()
