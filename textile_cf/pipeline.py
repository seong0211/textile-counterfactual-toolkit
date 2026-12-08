"""Generate once; evaluate the identical continuous tensor with every classifier."""
import json
from pathlib import Path
import platform
import numpy as np
from PIL import Image
import torch
from .io import (write_json, read_json, read_jsonl, sha256, CONDITIONS,
                 repeat_metadata, normalize_generator_repeats)
from .models import load_classifier, load_generator, configure_backend
from .metrics import image_metrics, difference_mask, prediction_metrics
from .preserved_training import get_transform, apply_segmentation_actions_255, pixel_to_255

def to_rgb(tensor):
    return pixel_to_255(tensor)[0].byte().permute(1, 2, 0).cpu().numpy()

def generate(config, output):
    output = Path(output)
    if not config.get('images') or not config.get('generators'):
        raise ValueError('Provide an image manifest and at least one generator.')
    generators = normalize_generator_repeats(config['generators'])
    # Validate all paths before creating a partial run.
    for item in config['images']:
        if not Path(item['path']).is_file():
            raise FileNotFoundError(item['path'])
    for g in generators:
        if not Path(g['checkpoint']).is_file():
            raise FileNotFoundError(g['checkpoint'])
    output.mkdir(parents=True, exist_ok=False)
    device = configure_backend(config, 'generation')
    transform = get_transform(224)
    batch_size = int(config.get('batch_size', 2))
    if batch_size < 1:
        raise ValueError('batch_size must be positive.')
    inputs = []
    image_hashes = {}
    for item in config['images']:
        with Image.open(item['path']) as image:
            inputs.append(transform(image.convert('RGB')))
        image_hashes[item['id']] = sha256(item['path'])
    inputs = torch.stack(inputs)
    np.savez_compressed(output/'originals.npz', normalized_rgb=inputs.numpy(),
                        image_ids=np.array([i['id'] for i in config['images']]))
    provenance = dict(config_sha256=config['_config_sha256'], image_sha256=image_hashes,
                      generator_sha256={g['id']: sha256(g['checkpoint']) for g in generators},
                      originals_sha256=sha256(output/'originals.npz'), device=str(device),
                      torch_version=str(torch.__version__), python_version=platform.python_version(),
                      generation_cudnn_tf32=torch.backends.cudnn.allow_tf32,
                      evaluation_domain='continuous normalized float32 tensors',
                      expected_cases=len(inputs)*len(generators), status='running',
                      expected_image_ids=[i['id'] for i in config['images']],
                      experiment_generators=[dict(id=g['id'], condition=g.get('condition','Reference'),
                          guiding_classifier=g['guiding_classifier'], target=g['target'],
                          **repeat_metadata(g)) for g in generators])
    write_json(output/'generation.json', provenance)
    count = 0
    with (output/'cases.jsonl').open('x', encoding='utf-8') as stream, torch.inference_mode():
        for g in generators:
            net = load_generator(g, device)
            folder = output/'tensors'/g['id']
            folder.mkdir(parents=True)
            for start in range(0, len(inputs), batch_size):
                original = inputs[start:start+batch_size].to(device)
                heads = net(original)
                _, _, modified, _ = apply_segmentation_actions_255(original, *heads, K=255,
                    change_threshold=5, keep_threshold=.4, epsilon=0., explore_mode='uniform', logits=False)
                if not torch.isfinite(modified).all():
                    raise ValueError('Nonfinite generator output.')
                metrics = image_metrics(original, modified)
                masks = difference_mask(original, modified).cpu().numpy()
                for offset, metric in enumerate(metrics):
                    idx = start + offset
                    identifier = config['images'][idx]['id']
                    tensor_path = folder/f'{identifier}.npz'
                    np.savez_compressed(tensor_path, normalized_rgb=modified[offset].cpu().numpy())
                    case = dict(case_id=f"{g['id']}__{identifier}", generator_id=g['id'], image_id=identifier,
                                guiding_classifier=g['guiding_classifier'], target=g['target'],
                                condition=g.get('condition', 'Reference'), **repeat_metadata(g),
                                tensor=tensor_path.relative_to(output).as_posix(), tensor_sha256=sha256(tensor_path), **metric)
                    if config.get('save_examples', True):
                        images = output/'examples'/g['id']/identifier
                        images.mkdir(parents=True)
                        Image.fromarray(to_rgb(original[offset:offset+1])).save(images/'original.png')
                        Image.fromarray(to_rgb(modified[offset:offset+1])).save(images/'modified.png')
                        Image.fromarray(masks[offset]).save(images/'difference_mask.png')
                    stream.write(json.dumps(case, allow_nan=False)+'\n')
                    count += 1
            del net
    if count != provenance['expected_cases']:
        raise RuntimeError('Generated case count mismatch.')
    provenance.update(status='complete', generated_cases=count, cases_sha256=sha256(output/'cases.jsonl'))
    write_json(output/'generation.json', provenance)
    return count

def evaluate(config, output):
    output = Path(output)
    generation = read_json(output/'generation.json')
    if generation['status'] != 'complete':
        raise ValueError('Generation did not complete.')
    if sha256(output/'cases.jsonl') != generation['cases_sha256'] or sha256(output/'originals.npz') != generation['originals_sha256']:
        raise ValueError('Generated manifest or original tensors changed.')
    cases = list(read_jsonl(output/'cases.jsonl'))
    if len(cases) != generation['expected_cases'] or len({c['case_id'] for c in cases}) != len(cases):
        raise ValueError('Missing or duplicate generated cases.')
    # Legacy files remain untouched; absent labels use their recorded trial.
    cases = [dict(case, **repeat_metadata(case)) for case in cases]
    with np.load(output/'originals.npz', allow_pickle=False) as data:
        originals = torch.from_numpy(data['normalized_rgb'].copy())
        indices = {name: i for i, name in enumerate(data['image_ids'].tolist())}
    # Hash each saved tensor once, before inference.
    for case in cases:
        if sha256(output/case['tensor']) != case['tensor_sha256']:
            raise ValueError('Generated tensor changed.')
    device = configure_backend(config, 'evaluation')
    batch_size = int(config.get('batch_size', 2))
    count = 0
    with (output/'predictions.jsonl').open('x', encoding='utf-8') as stream, torch.inference_mode():
        for classifier in config['classifiers']:
            model = load_classifier(classifier, config['checkpoint_class_names'], device)
            original_probs = torch.cat([model(x.to(device)).softmax(1).cpu() for x in originals.split(batch_size)]).numpy()
            for start in range(0, len(cases), batch_size):
                batch = cases[start:start+batch_size]
                arrays = []
                for case in batch:
                    with np.load(output/case['tensor'], allow_pickle=False) as data:
                        x = data['normalized_rgb'].copy()
                    if x.shape != (3,224,224) or x.dtype != np.float32 or not np.isfinite(x).all():
                        raise ValueError('Expected finite continuous float32 CHW tensor.')
                    arrays.append(torch.from_numpy(x))
                probs = model(torch.stack(arrays).to(device)).softmax(1).cpu().numpy()
                for case, p in zip(batch, probs):
                    op = original_probs[indices[case['image_id']]]
                    metrics = prediction_metrics(op, p, case['target'], case['mse_normalized'], CONDITIONS[case['condition']]['mse_lambda'])
                    row = dict(**{k:v for k,v in case.items() if k not in ['tensor', 'tensor_sha256']},
                               evaluation_classifier=classifier['name'],
                               self_evaluation=classifier['name']==case['guiding_classifier'],
                               original_probabilities=op.tolist(), modified_probabilities=p.tolist(), **metrics)
                    stream.write(json.dumps(row, allow_nan=False)+'\n')
                    count += 1
            del model
    expected = len(cases)*len(config['classifiers'])
    if count != expected:
        raise RuntimeError('Incomplete evaluation.')
    evaluation = dict(status='complete', predictions=count,
        generated_cases=len(cases), evaluator_count=len(config['classifiers']),
        evaluation_matmul_tf32=False, evaluation_cudnn_tf32=False,
        classifiers={c['name']:sha256(c['checkpoint']) for c in config['classifiers']},
        predictions_sha256=sha256(output/'predictions.jsonl'),
        expected_image_ids=list(indices))
    if 'experiment_generators' in generation:
        evaluation['experiment_generators'] = generation['experiment_generators']
    write_json(output/'evaluation.json', evaluation)
    return count
