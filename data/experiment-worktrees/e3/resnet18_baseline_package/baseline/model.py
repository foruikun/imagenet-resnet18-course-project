"""Use the linked HF architecture; NEVER download or load pretrained weights."""
import json
from pathlib import Path

from transformers import ResNetConfig, ResNetForImageClassification

ROOT = Path(__file__).resolve().parents[1]


def make_model():
    values = json.loads((ROOT / 'model_config.json').read_text(encoding='utf-8'))
    config = ResNetConfig.from_dict(values)
    expected = ([2, 2, 2, 2], [64, 128, 256, 512], 'basic', 64, 3, False)
    actual = (config.depths, config.hidden_sizes, config.layer_type,
              config.embedding_size, config.num_channels, config.downsample_in_first_stage)
    if actual != expected or config.num_labels != 1000:
        raise ValueError('本包只支持已核对的 microsoft/resnet-18 架构及1000类输出。')
    # Constructor performs random initialization. No from_pretrained call.
    return ResNetForImageClassification(config)
