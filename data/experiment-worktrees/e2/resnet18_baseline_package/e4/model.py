from collections import OrderedDict
import math

from torch import nn
from baseline.model import make_model as make_b0


def make_model(dropout_p=.2):
    if isinstance(dropout_p, bool) or not isinstance(dropout_p, (int, float)) or not math.isfinite(dropout_p) or not 0 <= dropout_p < 1:
        raise ValueError('dropout_p必须是[0,1)内的有限数值。')
    model = make_b0()
    # Dropout has no parameters and consumes no random numbers on construction.
    # Keep the original classifier names so initialization/state_dict remain identical.
    model.classifier = nn.Sequential(OrderedDict([
        ('0', model.classifier[0]),
        ('dropout', nn.Dropout(p=dropout_p)),
        ('1', model.classifier[1]),
    ]))
    return model
