"""ImageFolder data, WNID checks, reproducible subsets and inventory provenance."""
import random
import re
from collections import Counter
from pathlib import Path

from PIL import Image
from torch.utils.data import Subset
from torchvision import datasets, transforms as T

from .utils import digest

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def transforms_for(recipe, training):
    if training:
        operations = [T.RandomResizedCrop(recipe['image_size'], interpolation=T.InterpolationMode.BICUBIC,
                                          antialias=True), T.RandomHorizontalFlip()]
    else:
        operations = [T.Resize(recipe['resize_size'], interpolation=T.InterpolationMode.BICUBIC,
                                antialias=True), T.CenterCrop(recipe['image_size'])]
    return T.Compose(operations + [T.ToTensor(), T.Normalize(MEAN, STD)])


def validate_validation(ds, formal=True):
    if not formal:
        return
    counts = Counter(ds.targets)
    if len(ds.classes) != 1000 or len(ds) != 50000 or set(counts.values()) != {50}:
        raise ValueError('正式评估要求完整ImageNet验证集：1000类、每类50张、共50000张；不能使用测试集或验证子集。')
    if not all(re.fullmatch(r'n\d{8}', name) for name in ds.classes):
        raise ValueError('类别文件夹必须为官方WNID名称，例如n01440764。数字类别目录需要先核对映射，不能直接猜标签。')


def folder_dataset(root, split, recipe):
    folder = Path(root) / split
    if not folder.is_dir():
        raise ValueError(f'找不到目录：{folder}。需要train/类别/图片和val/类别/图片；tar需先解压整理，Parquet需先转换。')
    try:
        return datasets.ImageFolder(folder, transforms_for(recipe, split == 'train'))
    except (FileNotFoundError, OSError) as exc:
        raise ValueError(f'{split}目录无法按类别读取：{exc}。原始val散图须根据官方标签整理，不能按文件名猜类别。') from exc


def inventory(ds, selected=None):
    indices = range(len(ds)) if selected is None else selected
    root = Path(ds.root)
    return [(Path(ds.samples[i][0]).relative_to(root).as_posix(), ds.samples[i][1],
             Path(ds.samples[i][0]).stat().st_size) for i in indices]


def build_data(root, recipe, formal=True):
    training = folder_dataset(root, 'train', recipe)
    validation = folder_dataset(root, 'val', recipe)
    if training.class_to_idx != validation.class_to_idx:
        raise ValueError('train与val的class映射不一致，请检查类别名称、缺失目录和目录层级。')
    validate_validation(validation, formal)
    selected = list(range(len(training)))
    count = recipe['train_per_class']
    if count:
        by_class = [[] for _ in training.classes]
        for index, target in enumerate(training.targets):
            by_class[target].append(index)
        too_small = [training.classes[i] for i, group in enumerate(by_class) if len(group) < count]
        if too_small:
            raise ValueError(f'{len(too_small)}个类别不足每类{count}张，例如{too_small[:3]}。按实际训练子集统一修改train_per_class并提交配置；0表示使用现有全部训练图。')
        rng = random.Random(recipe['subset_seed'])
        selected = sorted(index for group in by_class for index in rng.sample(group, count))
    chosen = inventory(training, selected)
    val_inventory = inventory(validation)
    metadata = dict(n_train=len(selected), available_train=len(training), n_val=len(validation),
                    num_classes=len(training.classes), class_to_idx=training.class_to_idx,
                    selected_sha256=digest(chosen), validation_sha256=digest(val_inventory),
                    subset_seed=recipe['subset_seed'], train_per_class=count,
                    training_scope='full_by_count' if len(selected) == 1281167 else 'declared_training_subset',
                    fingerprint_definition='relative path, class index and file size; NOT image-content checksums')
    return Subset(training, selected), validation, metadata, chosen


def build_validation(root, recipe, expected, formal=True):
    ds = folder_dataset(root, 'val', recipe)
    validate_validation(ds, formal)
    if ds.class_to_idx != expected['class_to_idx'] or digest(inventory(ds)) != expected['validation_sha256']:
        raise ValueError('验证集类别映射或路径/大小清单与checkpoint记录不一致。')
    return ds


def decode_audit(training, validation, full=False, limit=32):
    checked = {}
    for name, ds in [('train', training), ('val', validation)]:
        count = len(ds) if full else min(limit, len(ds))
        indices = list(range(count)) if full else [i*len(ds)//count for i in range(count)]
        for pos, index in enumerate(indices):
            if isinstance(ds, Subset):
                filename = ds.dataset.samples[ds.indices[index]][0]
            else:
                filename = ds.samples[index][0]
            try:
                with Image.open(filename) as image:
                    image.convert('RGB').load()
            except (OSError, ValueError) as exc:
                raise ValueError(f'图片解码失败：{filename}；{exc}') from exc
            if full and pos % 10000 == 0:
                print(f'解码检查 {name}: {pos}/{count}', flush=True)
        checked[name] = count
    return dict(checked=checked, full_selected_training_and_val=full)
