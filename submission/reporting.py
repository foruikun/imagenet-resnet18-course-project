"""Rebuild submission tables and figures from unchanged original evidence."""
import csv
import json
from pathlib import Path

from .project import ROOT,EXPERIMENTS,get_experiment,build_summary,read_json


def histories():
    result={}
    for name in EXPERIMENTS:
        with (get_experiment(name)['records']/'history.csv').open(encoding='utf-8-sig',newline='') as file:
            result[name]=[{key:float(value) for key,value in row.items()} for row in csv.DictReader(file)]
        if [int(x['epoch']) for x in result[name]]!=list(range(1,91)):
            raise ValueError(f'{name} 训练历史不包含连续的90轮。')
    return result


def generate(output=None,figures=False):
    out=Path(output) if output is not None else ROOT/'results'
    out.mkdir(parents=True,exist_ok=True)
    rows=build_summary()
    with (out/'experiments.csv').open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (out/'experiments.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    table=['# 总实验表','',
        '原始训练与验证结果；全部从对应 result.json 和 experiment_record.csv 重建。差值单位为百分点。','',
        '| 实验 | 负责人 | 实际训练操作者 | 复核分工 | Top-1 | Top-5 | ΔTop-1 | ΔTop-5 | 训练时长 | 训练提交 |',
        '|---|---|---|---|---:|---:|---:|---:|---:|---|']
    for r in rows:
        table.append(f"| {r['experiment_id']} | {r['owner']} | {r['training_operator']} | {r['reviewer']} | {r['top1']:.3f}% | {r['top5']:.3f}% | {r['delta_top1_pp']:+.3f} | {r['delta_top5_pp']:+.3f} | {r['training_hours']:.2f} h | `{r['commit'][:7]}` |")
    table+=['','统一条件：100000张固定训练子集（1000类，每类100张）；50000张完整验证集（每类50张）；224输入；batch size 64；90轮；训练种子2026；子集种子31415；RTX 4070 Ti 12GB。',
        '', 'B0 为四项单因素改动的公共去除对照，未额外训练改动强度或多因素联合消融组。',
        '', '负责人、原始日志中的实际训练操作者和复核分工分列保存。完整 commit、配置和证据位置见 experiments.csv。',
        '', '训练时长采用原日志 elapsed_seconds 口径（训练循环及其验证），不等同于纯前向/反向时间；E1/E2/E4处于相近的运行时间区间，不能据此宣称正则化方法造成固定速度差。']
    (out/'README.md').write_text('\n'.join(table)+'\n',encoding='utf-8')
    curves=histories()
    overview={}
    for name,hist in curves.items():
        best=max(hist,key=lambda x:x['top1'])
        e40=hist[39];last=hist[-1]
        overview[name]=dict(final_top1=last['top1'],final_top5=last['top5'],
            epoch40_top1=e40['top1'],epoch40_top5=e40['top5'],
            final_minus_epoch40_top1_pp=round(last['top1']-e40['top1'],6),
            best_logged_top1=best['top1'],best_logged_epoch=int(best['epoch']),
            final_train_top1=last.get('train_top1'),final_train_top5=last.get('train_top5'),
            final_val_loss=last['val_loss'],reported_checkpoint_rule='last_epoch_not_validation_best')
    (out/'curve_statistics.json').write_text(json.dumps(overview,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if figures:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        plots=out/'figures';plots.mkdir(exist_ok=True)
        colors=['#68788a','#29947e','#d59137','#8572b3','#2863a9']
        fig,axes=plt.subplots(1,2,figsize=(10.5,4),layout='constrained')
        for ax,key,label in zip(axes,['top1','top5'],['Top-1 accuracy (%)','Top-5 accuracy (%)']):
            bars=ax.bar(EXPERIMENTS,[r[key] for r in rows],color=colors,width=.62)
            ax.bar_label(bars,fmt='%.3f',padding=3,fontsize=9)
            ax.set_ylabel(label);ax.set_ylim(0,80 if key=='top5' else 55);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        fig.suptitle('Recorded final-epoch results | 100k train / 50k validation | one seed')
        fig.savefig(plots/'accuracy_comparison.png',dpi=180);plt.close(fig)
        fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
        for name,color in zip(EXPERIMENTS,colors):
            hist=curves[name];x=[r['epoch'] for r in hist]
            for ax,key in zip(axes,['top1','top5','val_loss']):ax.plot(x,[r[key] for r in hist],label=name,color=color,lw=1.5)
        for ax,title in zip(axes,['Validation Top-1 (%)','Validation Top-5 (%)','Validation cross-entropy']):
            ax.set_title(title);ax.set_xlabel('Epoch');ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.savefig(plots/'validation_curves.png',dpi=180);plt.close(fig)
        fig,axes=plt.subplots(1,5,figsize=(16,3.4),layout='constrained',sharey=True)
        for ax,name,color in zip(axes,EXPERIMENTS,colors):
            hist=curves[name];x=[r['epoch'] for r in hist]
            ax.plot(x,[r['train_top1'] for r in hist],label='Train Top-1 (augmented)',color=color)
            ax.plot(x,[r['top1'] for r in hist],label='Validation Top-1',color='#b5544e')
            ax.set_title(name);ax.set_xlabel('Epoch');ax.grid(alpha=.2)
        axes[0].set_ylabel('Accuracy (%)');axes[-1].legend(fontsize=7)
        fig.suptitle('Train/validation curves: diagnostic, training augmentation differs')
        fig.savefig(plots/'train_validation_top1.png',dpi=180);plt.close(fig)
    print('Generated:',out)
    return rows
