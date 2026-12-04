"""Five actual experiments, protected provenance, and evidence-derived summaries."""
import csv
import hashlib
import importlib
import io
import json
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ('B0', 'E1', 'E2', 'E3', 'E4')
OWNERS = dict(B0='蔡毓林', E1='蔡毓林', E2='范博文', E3='刘锦鹏', E4='余墨涵')
REVIEWERS = dict(B0='全组确认', E1='范博文', E2='刘锦鹏', E3='余墨涵', E4='蔡毓林')
CHANGES = dict(B0='统一基线，无额外改动', E1='ColorJitter: brightness/contrast/saturation=0.2, hue=0',
               E2='RandomErasing: p=0.5, scale=[0.02,0.33], ratio=[0.3,3.3], value=0',
               E3='训练损失 label_smoothing=0.1', E4='分类头前 Dropout(p=0.2)')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha256(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):value.update(block)
    return value.hexdigest()


def get_experiment(name, root=None):
    if name not in EXPERIMENTS:
        raise ValueError(f'仅支持已完成实验 {", ".join(EXPERIMENTS)}；未运行的消融组不属于最终入口。')
    root=Path(root) if root is not None else ROOT
    parent=root if name=='B0' else root/'data/experiment-worktrees'/name.lower()
    package=parent/'resnet18_baseline_package'
    return dict(id=name, package=package, records=parent/'records'/name,
                config=root/'configs'/f'{name}.json',
                checkpoint=package/'runs'/('baseline' if name=='B0' else name)/'last.pt')


def checked_output_path(path, root=None, allow_existing_directory=False):
    root=(Path(root) if root is not None else ROOT).resolve()
    path=Path(path).expanduser().resolve()
    protected=[root/name for name in ('records','data','resnet18_baseline_package','results','configs','submission','docs','tests')]
    if path==root or any(path==parent or parent in path.parents for parent in protected):
        raise ValueError('输出不能写入已归档的源码、配置、结果或核验记录；请使用 outputs/ 或仓库外新目录。')
    if path.exists() and not (allow_existing_directory and path.is_dir()):
        raise FileExistsError(f'输出已存在，不覆盖：{path}')
    return path


def training_command(name, action, data, operator, run_dir):
    if action not in ('train','resume'):raise ValueError('训练动作只能为 train 或 resume。')
    if not operator or not operator.strip():raise ValueError('必须显式填写实际执行人 --operator。')
    info=get_experiment(name)
    entry=info['package']/('run_baseline.py' if name=='B0' else f'run_{name.lower()}.py')
    return [sys.executable,str(entry),action,'--config',str(info['config']),'--data',str(data),
            '--operator',operator.strip(),'--out' if name=='B0' else '--run-dir',str(run_dir)]


def verify_recorded_sources(name, root=None, metadata=None):
    info=get_experiment(name,root)
    reference=read_json(info['records']/'metadata.json')
    meta=metadata if metadata is not None else reference
    if (meta.get('source',{}).get('files')!=reference['source']['files']
            or meta.get('source',{}).get('sha256')!=reference['source']['sha256']):
        raise ValueError('权重必须包含与独立归档记录一致的完整来源文件清单及摘要。')
    if meta.get('recipe')!=reference['recipe']:
        raise ValueError('权重固定配方与已归档实验不一致。')
    failed=[]
    for relative,expected in meta['source']['files'].items():
        base=info['package'].parent if relative.startswith(('resnet18_baseline_package/','records/')) else info['package']
        path=(base/relative).resolve()
        if not path.is_relative_to(info['package'].parent.resolve()):
            raise ValueError(f'非法来源清单路径：{relative}')
        if not path.is_file():failed.append(relative);continue
        content=path.read_bytes()
        candidates={hashlib.sha256(content).hexdigest(),hashlib.sha256(content.replace(b'\r\n',b'\n')).hexdigest()}
        if expected not in candidates:failed.append(relative)
    if failed:raise ValueError(f'{name} 历史来源文件不匹配：{failed}')
    return dict(verified=True,files=len(meta['source']['files']),training_source_sha256=meta['source']['sha256'])


def checkpoint_manifest_status(name,path,digest):
    info=get_experiment(name)
    manifests={}
    for line in (ROOT/'MODEL_SHA256SUMS.txt').read_text().splitlines():
        value,relative=line.split('  ',1)
        if relative.startswith(info['package'].relative_to(ROOT).as_posix()+'/runs/'):
            manifests[(ROOT/relative).resolve()]=value
    expected=manifests.get(Path(path).resolve())
    if expected is not None and digest!=expected:
        raise ValueError('默认归档权重未通过独立的仓库 SHA-256 清单校验。')
    return digest in manifests.values()


def write_new_json(path,value):
    text=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as stream:stream.write(text)


def verify_checksum_file(manifest):
    manifest=Path(manifest);count=0
    for line in manifest.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():continue
        expected,relative=line.split('  ',1)
        path=(manifest.parent/relative).resolve()
        if not path.is_relative_to(manifest.parent.resolve()):raise ValueError('交付清单含非法相对路径。')
        if not path.is_file():raise ValueError(f'交付文件缺失：{path}')
        content=path.read_bytes()
        if expected not in {hashlib.sha256(content).hexdigest(),hashlib.sha256(content.replace(b'\r\n',b'\n')).hexdigest()}:
            raise ValueError(f'交付校验失败：{path}')
        count+=1
    if not count:raise ValueError('交付清单为空。')
    return dict(verified=True,files=count,policy='Git blob bytes, or checkout CRLF normalized to LF')


def build_summary(root=None):
    root=Path(root) if root is not None else ROOT
    b0=read_json(get_experiment('B0',root)['records']/'result.json')
    rows=[]
    for name in EXPERIMENTS:
        info=get_experiment(name,root);result=read_json(info['records']/'result.json')
        meta=result['metadata'];recipe=meta['recipe'];data=meta['data']
        with (info['records']/'experiment_record.csv').open(encoding='utf-8-sig',newline='') as file:
            csvrow=next(csv.DictReader(file))
        if not result['formal'] or result['status']!='complete' or result['evaluated_images']!=50000:
            raise ValueError(f'{name} 不是已完成完整验证集的正式记录。')
        for key in ('seed','subset_seed','train_per_class','image_size','resize_size','epochs','batch_size','lr','momentum','weight_decay','lr_step','lr_gamma'):
            if recipe[key]!=b0['metadata']['recipe'][key]:raise ValueError(f'{name} 受控条件不同：{key}')
        for key in ('n_train','n_val','class_to_idx','selected_sha256','validation_sha256'):
            if data[key]!=b0['metadata']['data'][key]:raise ValueError(f'{name} 数据对照不一致：{key}')
        row=dict(experiment_id=name,model='Transformers ResNet-18, random initialization',owner=OWNERS[name],
                 training_operator=csvrow['operator'],reviewer=REVIEWERS[name],change=CHANGES[name],control='—' if name=='B0' else 'B0',
                 seed=recipe['seed'],subset_seed=recipe['subset_seed'],n_train=data['n_train'],n_val=data['n_val'],
                 train_per_class=recipe['train_per_class'],input_size=recipe['image_size'],batch_size=recipe['batch_size'],epochs=result['epoch'],
                 gpu=csvrow['gpu'],training_hours=result['elapsed_seconds']/3600,
                 top1=result['top1'],top5=result['top5'],val_loss=result['val_loss'],
                 delta_top1_pp=round(result['top1']-b0['top1'],6),delta_top5_pp=round(result['top5']-b0['top5'],6),
                 commit=meta['git']['commit'],source_sha256=meta['source']['sha256'],
                 records=info['records'].relative_to(root).as_posix(),checkpoint=info['checkpoint'].relative_to(root).as_posix(),
                 extra_ablation_run=False)
        if float(csvrow['top1'])!=row['top1'] or float(csvrow['top5'])!=row['top5']:
            raise ValueError(f'{name} CSV 与 result.json 指标不同。')
        rows.append(row)
    return rows


def _legacy_modules(name):
    info=get_experiment(name)
    sys.path.insert(0,str(info['package']))
    model_module=importlib.import_module('e4.model' if name=='E4' else 'baseline.model')
    data_module=importlib.import_module('baseline.data')
    training_module=importlib.import_module('baseline.training' if name=='B0' else 'e4.training')
    return model_module,data_module,training_module


def verify_official_labels(data_root, dataset):
    """Explicit official-filename mode, with original devkit checksum and every label."""
    data_root=Path(data_root)
    kit=data_root/'ILSVRC2012_devkit_t12.tar.gz'
    if not kit.is_file() or hashlib.md5(kit.read_bytes()).hexdigest()!='fa75699e90414af021442c21a62c3abf':
        raise ValueError('official 模式要求数据根目录中有 MD5 匹配的官方 ILSVRC2012_devkit_t12.tar.gz。')
    from scipy.io import loadmat
    with tarfile.open(kit,'r:gz') as archive:
        labels=[int(x) for x in archive.extractfile('ILSVRC2012_devkit_t12/data/ILSVRC2012_validation_ground_truth.txt').read().split()]
        synsets=loadmat(io.BytesIO(archive.extractfile('ILSVRC2012_devkit_t12/data/meta.mat').read()),squeeze_me=True)['synsets']
    wnids={int(x['ILSVRC2012_ID']):str(x['WNID']) for x in synsets if int(x['num_children'])==0}
    seen=set()
    for filename,target in dataset.samples:
        basename=Path(filename).name
        if not (basename.startswith('ILSVRC2012_val_') and basename.endswith('.JPEG')):
            raise ValueError('official 模式不接受猜测标签的非官方文件名。')
        index=int(Path(filename).stem.rsplit('_',1)[1])-1
        if index in seen or not 0<=index<50000 or dataset.classes[target]!=wnids[labels[index]]:
            raise ValueError(f'官方标签或图片编号不匹配：{filename}')
        seen.add(index)
    if len(labels)!=50000 or len(seen)!=50000:raise ValueError('官方验证集未覆盖完整 50000 张。')
    return dict(checked_images=50000,all_labels_match_official_devkit=True,devkit_md5='fa75699e90414af021442c21a62c3abf')


def validate_checkpoint_identity(metadata,expected):
    get_experiment(expected)
    allowed={expected,'baseline'} if expected=='B0' else {expected}
    if (metadata.get('experiment',expected) not in allowed
            or metadata['recipe'].get('experiment_id')!=expected or not metadata.get('formal')):
        raise ValueError('权重实验编号不匹配或不是正式训练产物。')


def evaluate(args):
    import torch
    import numpy as np
    from numpy._core.multiarray import _reconstruct
    from torch.utils.data import Subset
    info=get_experiment(args.experiment)
    checkpoint=Path(args.checkpoint) if args.checkpoint else info['checkpoint']
    if not checkpoint.is_file():raise FileNotFoundError(f'找不到权重：{checkpoint}；克隆后请安装 Git LFS 并运行 git lfs pull。')
    with checkpoint.open('rb') as file:
        if file.read(64).startswith(b'version https://git-lfs.github.com/spec/v1'):
            raise ValueError('当前文件是 Git LFS 指针；请先运行 git lfs pull。')
    out=checked_output_path(args.out or ROOT/'outputs'/args.experiment/(datetime.now().strftime('%Y%m%d_%H%M%S')+'.json'))
    torch.serialization.add_safe_globals([torch.torch_version.TorchVersion,_reconstruct,np.ndarray,np.dtype,type(np.dtype('uint32'))])
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    meta=state['metadata']
    validate_checkpoint_identity(meta,args.experiment)
    provenance=verify_recorded_sources(args.experiment,metadata=meta)
    checkpoint_hash=sha256(checkpoint)
    registered=checkpoint_manifest_status(args.experiment,checkpoint,checkpoint_hash)
    model_module,data_module,training_module=_legacy_modules(args.experiment)
    cfg=dict(meta['recipe'])
    dataset=data_module.folder_dataset(args.data,'val',cfg)
    data_module.validate_validation(dataset,formal=True)
    if dataset.class_to_idx!=meta['data']['class_to_idx']:raise ValueError('验证集与权重的1000类映射不一致。')
    from baseline.utils import digest,environment
    inventory_sha=digest(data_module.inventory(dataset))
    same_inventory=inventory_sha==meta['data']['validation_sha256']
    label_audit=None
    if args.validation_layout=='original' and not same_inventory:
        raise ValueError('原始验证清单不匹配。若使用官方文件名，请显式指定 --validation-layout official，并提供官方 devkit。')
    if args.validation_layout=='official':label_audit=verify_official_labels(args.data,dataset)
    device='cuda' if args.device=='auto' and torch.cuda.is_available() else ('cpu' if args.device=='auto' else args.device)
    if device=='cuda' and not torch.cuda.is_available():raise ValueError('指定 CUDA，但当前环境没有可用 CUDA。')
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True,warn_only=True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    model=model_module.make_model(cfg['dropout_p']) if args.experiment=='E4' else model_module.make_model()
    model.load_state_dict(state['model'],strict=True)
    model=model.to(device).eval()
    if args.smoke_images:
        if not 1<=args.smoke_images<=50000:raise ValueError('--smoke-images 必须介于1与50000之间。')
        dataset=Subset(dataset,[i*len(dataset)//args.smoke_images for i in range(args.smoke_images)])
    started=__import__('time').perf_counter()
    print(f'{args.experiment}: {len(dataset)} images, {device}, layout={args.validation_layout}',flush=True)
    metrics=training_module.evaluate_model(model,dataset,cfg,torch.device(device),progress=True) if args.experiment!='B0' else training_module.evaluate_model(model,dataset,cfg,torch.device(device))
    result=dict(**metrics,formal=not bool(args.smoke_images),scope='smoke_only' if args.smoke_images else 'full_validation',
                experiment=args.experiment,epoch=state['epoch'],elapsed_seconds=__import__('time').perf_counter()-started,
                checkpoint=str(checkpoint.resolve()),checkpoint_sha256=checkpoint_hash,source_verification=provenance,
                checkpoint_registration='archived_manifest' if registered else 'custom_weight_not_archived_result',
                recipe=cfg,training_git=meta['git'],environment=environment(),evaluation_device=device,cpu_threads=args.threads,
                validation_layout=args.validation_layout,validation_inventory_sha256=inventory_sha,
                training_validation_inventory_sha256=meta['data']['validation_sha256'],exact_inventory_match=same_inventory,
                official_label_audit=label_audit,completed_at_utc=datetime.now(timezone.utc).isoformat())
    write_new_json(out,result)
    print(json.dumps(metrics,ensure_ascii=False));print('Saved:',out)
    return result


def smoke(name):
    import torch
    verify_recorded_sources(name)
    module,_,_=_legacy_modules(name)
    cfg=read_json(get_experiment(name)['config'])
    torch.set_num_threads(2)
    model=module.make_model(cfg['dropout_p']) if name=='E4' else module.make_model()
    with torch.inference_mode():logits=model.eval()(pixel_values=torch.zeros(2,3,64,64)).logits
    if tuple(logits.shape)!=(2,1000) or not torch.isfinite(logits).all():raise ValueError('模型结构短测失败。')
    print(f'{name}: artificial-image structure smoke passed; NOT an ImageNet experiment result.')
