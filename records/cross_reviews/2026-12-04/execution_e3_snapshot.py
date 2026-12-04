"""Evaluate the archived E3 checkpoint on the official validation archive, CPU."""
import os
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'package'))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    import torch
    import numpy as np
    from numpy._core.multiarray import _reconstruct
    from torch.utils.data import Subset
    from baseline.model import make_model
    from baseline.data import folder_dataset,validate_validation,inventory
    from baseline.utils import digest,environment,write_json
    from e3.control import source_fingerprint
    from e4.training import evaluate_model
    torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True,warn_only=True)
    torch.serialization.add_safe_globals([torch.torch_version.TorchVersion,_reconstruct,np.ndarray,np.dtype,type(np.dtype('uint32'))])
    checkpoint=ROOT.parent/'e3_checkpoint/last.pt'
    actual_hash=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert actual_hash=='c4f967ef8d7796440c71be9b50644e1211a8cb842a0c830bc4b2926a0b904e97'
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    meta=state['metadata']
    assert meta['experiment']=='E3' and state['epoch']==90 and meta['formal']
    assert source_fingerprint()['sha256']==meta['source']['sha256'],'Source differs from training'
    cfg=dict(meta['recipe'])
    dataset=folder_dataset(ROOT.parent,'val',cfg)
    validate_validation(dataset,formal=True)
    assert dataset.class_to_idx==meta['data']['class_to_idx']
    data_hash=digest(inventory(dataset))
    model=make_model()
    model.load_state_dict(state['model'],strict=True)
    model.eval()
    if args.pilot:
        dataset=Subset(dataset,[i*len(dataset)//256 for i in range(256)])
    print('Mode:', '256-image timing pilot' if args.pilot else 'FULL 50000-image independent evaluation',flush=True)
    print('Device: CPU, threads=6, FP32; original model source verified; official WNID labels verified',flush=True)
    print('Original validation path/size inventory matches:',data_hash==meta['data']['validation_sha256'],flush=True)
    started=time.perf_counter()
    metrics=evaluate_model(model,dataset,cfg,torch.device('cpu'),progress=True)
    elapsed=time.perf_counter()-started
    result=dict(status='complete',scope='timing_pilot' if args.pilot else 'full_official_validation_independent_evaluation',
        **metrics,elapsed_seconds=elapsed,images_per_second=len(dataset)/elapsed,
        estimated_full_minutes=elapsed*50000/len(dataset)/60,
        checkpoint=str(checkpoint),checkpoint_sha256=actual_hash,epoch=state['epoch'],
        training_source_sha256=meta['source']['sha256'],source_verified=True,recipe=cfg,
        training_git=meta['git'],environment=environment(),cpu_threads=6,
        validation_archive_md5='29b22e2961454d5413ddabcf34fc5622',
        validation_inventory_sha256=data_hash,training_validation_inventory_sha256=meta['data']['validation_sha256'],
        exact_inventory_match=data_hash==meta['data']['validation_sha256'],
        limitations=['CPU FP32 evaluation; training was on CUDA.',
          'Official validation images and labels; original experiment used Parquet-derived filenames, so original path/size inventory cannot be reproduced here.',
          'Assistant-assisted evaluation; this does not identify or sign for a human reviewer.'])
    write_json(ROOT/('pilot.json' if args.pilot else 'independent_eval_cpu.json'),result)
    print('\nRESULT '+json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':
    main()
