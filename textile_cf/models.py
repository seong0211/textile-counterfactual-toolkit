"""Frozen classifiers and checkpoint-compatible generator architectures."""
import numpy as np
import torch
from torch import nn
from torchvision import models
from .preserved_training import UNetRGBAction, IMAGENET_MEAN, IMAGENET_STD
from .ablation_components import SegNetRGBAction
from .io import sha256, ARCHITECTURES

def load_checkpoint(path, expected_sha256=None):
    if expected_sha256 and sha256(path) != expected_sha256:
        raise ValueError('Checkpoint SHA-256 mismatch.')
    return torch.load(path, map_location='cpu', weights_only=True)

def load_classifier(item, class_names, device):
    name = item['name']
    if name not in ARCHITECTURES:
        raise ValueError(name)
    ck = load_checkpoint(item['checkpoint'], item.get('sha256'))
    if list(ck.get('class_names', [])) != list(class_names):
        raise ValueError(f'{name}: checkpoint class order does not match configuration.')
    if ck.get('arch', name) != name or ck.get('image_size', 224) != 224:
        raise ValueError('Checkpoint architecture/image size mismatch.')
    if not np.allclose(ck.get('im_mean', IMAGENET_MEAN), IMAGENET_MEAN) or not np.allclose(ck.get('im_std', IMAGENET_STD), IMAGENET_STD):
        raise ValueError('Checkpoint preprocessing mismatch.')
    model = getattr(models, name)(weights=None)
    if name == 'resnet50':
        model.fc = nn.Linear(model.fc.in_features, 11)
    else:
        index = 2 if name == 'convnext_tiny' else 1
        model.classifier[index] = nn.Linear(model.classifier[index].in_features, 11)
    state = next((ck[k] for k in ['model', 'model_state_dict', 'state_dict'] if k in ck), None)
    if state is None:
        raise ValueError('Missing classifier state dictionary.')
    state = {k.removeprefix('module.').removeprefix('backbone.'): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False)

def load_generator(item, device):
    ck = load_checkpoint(item['checkpoint'], item.get('sha256'))
    if int(ck.get('target_cls_idx', -1)) != item['target']:
        raise ValueError('Generator target class mismatch.')
    keys = [k for k in ['unet_state_dict', 'segnet_state_dict'] if k in ck]
    if len(keys) != 1:
        raise ValueError('Expected exactly one generator state dictionary.')
    net = SegNetRGBAction() if item['architecture'] == 'segnet' else UNetRGBAction()
    net.load_state_dict({k.removeprefix('module.'): v for k, v in ck[keys[0]].items()}, strict=True)
    return net.to(device).eval().requires_grad_(False)

def configure_backend(config, stage):
    torch.set_num_threads(int(config.get('threads', 2)))
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    # Historical generation and classifier evaluation used different backend settings.
    torch.backends.cudnn.allow_tf32 = bool(config.get('generation_cudnn_tf32', True)) if stage == 'generation' else False
    return torch.device(config.get('device', 'cpu'))
