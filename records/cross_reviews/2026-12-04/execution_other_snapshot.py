"""Read-only checkpoint evaluation using the archived experiment implementation."""
import os
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse
import hashlib
import importlib
import json
import sys
import time
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('experiment',choices=['E1','E2','E4'])
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    out=ROOT/args.experiment
    sys.path.insert(0,str(out/'resnet18_baseline_package'))
    import torch
    import numpy as np
    from numpy._core.multiarray import _reconstruct
    from baseline.data import folder_dataset,validate_validation,inventory
    from baseline.utils import digest,environment,write_json
    from e4.training import evaluate_model
    fingerprint=importlib.import_module(args.experiment.lower()+'.control').source_fingerprint
    builder=importlib.import_module('e4.model' if args.experiment=='E4' else 'run_'+args.experiment.lower()).make_model
    torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True,warn_only=True)
    torch.serialization.add_safe_globals([torch.torch_version.TorchVersion,_reconstruct,np.ndarray,np.dtype,type(np.dtype('uint32'))])
    verified=json.loads((ROOT/'verified_inputs.json').read_text(encoding='utf-8'))
    expected=next(x for x in verified if x['experiment']==args.experiment)
    checkpoint=out/'last.pt'
    actual_hash=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert actual_hash==expected['sha256']
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    meta=state['metadata']
    assert meta['experiment']==args.experiment and state['epoch']==90 and meta['formal']
    actual_source=fingerprint()
    differences=[name for name,value in meta['source']['files'].items() if actual_source['files'].get(name)!=value]
    assert actual_source['sha256']==meta['source']['sha256'],f'Source differs: {differences}'
    cfg=dict(meta['recipe'])
    model=builder(cfg.get('dropout_p',0.))
    model.load_state_dict(state['model'],strict=True)
    model.eval()
    if args.check_only:
        write_json(out/'preflight.json',dict(experiment=args.experiment,checkpoint_verified=True,source_verified=True,model_loaded_strictly=True,epoch=state['epoch'],recipe=cfg))
        print(args.experiment,'preflight passed',flush=True)
        return
    dataset=folder_dataset(ROOT.parent,'val',cfg)
    validate_validation(dataset,formal=True)
    assert dataset.class_to_idx==meta['data']['class_to_idx']
    data_hash=digest(inventory(dataset))
    print(args.experiment,'FULL 50000-image independent evaluation; CPU, threads=6, FP32',flush=True)
    print('Source verified; class mapping verified; same original inventory:',data_hash==meta['data']['validation_sha256'],flush=True)
    started=time.perf_counter()
    start_time=datetime.now(timezone.utc).isoformat()
    metrics=evaluate_model(model,dataset,cfg,torch.device('cpu'),progress=True)
    elapsed=time.perf_counter()-started
    original=json.loads((out/'original_independent_eval.json').read_text(encoding='utf-8-sig'))
    delta={key:metrics[key]-original[key] for key in ['top1','top5','val_loss']}
    result=dict(status='complete',experiment=args.experiment,scope='full_official_validation_independent_evaluation',
        **metrics,elapsed_seconds=elapsed,images_per_second=len(dataset)/elapsed,
        started_at_utc=start_time,completed_at_utc=datetime.now(timezone.utc).isoformat(),
        checkpoint=str(checkpoint),checkpoint_sha256=actual_hash,epoch=state['epoch'],
        training_source_sha256=meta['source']['sha256'],source_verified=True,recipe=cfg,
        training_git=meta['git'],environment=environment(),cpu_threads=6,
        original_metrics={key:original[key] for key in ['top1','top5','val_loss']},delta_vs_original=delta,
        validation_archive_md5='29b22e2961454d5413ddabcf34fc5622',
        validation_inventory_sha256=data_hash,training_validation_inventory_sha256=meta['data']['validation_sha256'],
        exact_inventory_match=data_hash==meta['data']['validation_sha256'],
        limitations=['CPU FP32 evaluation; original experiment used CUDA.',
          'Official validation images and labels; original experiment used Parquet-derived filenames, so original path/size inventory differs.',
          'Assistant-assisted evaluation; no human reviewer signature is implied.'])
    write_json(out/'independent_eval_cpu.json',result)
    print('\nRESULT '+json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':
    main()
