"""Portable entry point over the preserved generator-training experiment."""
from pathlib import Path
import random
import numpy as np
import torch
from .io import CONDITIONS, write_json, sha256
from .models import load_classifier, configure_backend
from .ablation_components import build_module

def train(config, output, classifier_name, target, condition='Reference', seed=42, max_epochs=None):
    if not 1 <= target <= 10:
        raise ValueError('Target must be a defect class (1..10).')
    item = next(c for c in config['classifiers'] if c['name'] == classifier_name)
    train_dir, validation_dir = Path(item['train_dir']), Path(item['validation_dir'])
    extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    training = sorted(p for p in train_dir.iterdir() if p.suffix.lower() in extensions and p.is_file())
    validation = sorted(p for p in validation_dir.iterdir() if p.suffix.lower() in extensions and p.is_file())
    if not training or not validation:
        raise ValueError('Both training and validation folders must contain images.')
    train_hashes = [sha256(p) for p in training]
    valid_hashes = [sha256(p) for p in validation]
    if set(train_hashes) & set(valid_hashes):
        raise ValueError('Training and validation folders contain identical image files.')
    evaluation_hashes = {sha256(i['path']) for i in config.get('images', [])}
    if evaluation_hashes & (set(train_hashes) | set(valid_hashes)):
        raise ValueError('Held-out evaluation images must not be used for training/selection.')
    device = configure_backend(config, 'generation')
    # Strictly validate class order and weights before allocating a generator.
    frozen_classifier = load_classifier(item, config['checkpoint_class_names'], device)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    source = Path(__file__).with_name('preserved_training.py')
    module, audit = build_module(source, classifier_name, CONDITIONS[condition])
    # Reuse the already validated model; legacy code's second loading call is unnecessary.
    module.CNN = lambda **kwargs: frozen_classifier
    module.load_resnet50_checkpoint_into_cnn = lambda model, path, device: None
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    module.BASE_SAVE_DIR = str(output)
    settings = config.get('training', {})
    epochs = max_epochs if max_epochs is not None else int(settings.get('max_epochs', 100000))
    if epochs < 1:
        raise ValueError('max_epochs must be positive.')
    record = dict(condition=condition, classifier=classifier_name, target=target, seed=seed,
                  checkpoint_sha256=sha256(item['checkpoint']), train_image_sha256=train_hashes,
                  validation_image_sha256=valid_hashes, source_sha256=sha256(source),
                  settings=dict(batch_size=32, validation_batch_size=11, image_size=224,
                                optimizer='Adam', learning_rate=1e-4, max_epochs=epochs,
                                patience=int(settings.get('patience',100)), initial_epsilon=0.0),
                  patch_audit=audit, status='running')
    write_json(output/'training.json', record)
    module.run_for_target_class(target, device, str(train_dir), str(validation_dir), item['checkpoint'],
                                num_epochs=epochs, patience=record['settings']['patience'], init_epsilon=0.0)
    record['status'] = 'complete'
    write_json(output/'training.json', record)
