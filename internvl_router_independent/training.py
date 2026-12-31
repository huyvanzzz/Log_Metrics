"""CRB recipe, best validation MSE, then validation-only policy calibration."""
from pathlib import Path

import numpy as np
import torch

from internvl_benchmark.store import atomic_json, digest, identity, read_json
from internvl_router.config import RECIPE
from internvl_router.labels import degradation
from internvl_router.training import precision, predict_logits, seed_everything
from internvl_router_reg.losses import predict_numpy
from internvl_router_reg.policy import calibrate_lambda, choose, cost_matrix
from internvl_router_reg.training import train
from .config import Config, config_for
from .data import Inputs
from .metrics import evaluate, operating_points
from .model import make_model, parameter_report

RECIPE10 = dict(RECIPE, epochs=10)


def load_best(trained, variant, device='cuda:0'):
    trained = Path(trained)
    meta = read_json(trained/variant/'model.json')
    expected = meta['identity']
    if (expected['variant'] != variant or expected['config'] != config_for(variant).to_dict() or
            expected['recipe'] != RECIPE10 or expected['version'] != read_json(trained/'version.json') or
            expected['settings'] != read_json(trained/'settings.json') or
            expected['inputs_meta_sha'] != digest(trained/'inputs_meta.json') or
            identity(expected) != meta['fingerprint']):
        raise ValueError('Checkpoint config/recipe/provenance mismatch')
    checkpoint = trained/variant/'checkpoints/best.pt'
    if digest(checkpoint) != meta['best_sha']:
        raise ValueError('Best checkpoint checksum mismatch')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if state['fingerprint'] != meta['fingerprint'] or state['loss'] != 'soft_bce':
        raise ValueError('Checkpoint training identity mismatch')
    model = make_model(Config(**expected['config']))
    model.load_state_dict(state['model'], strict=True)
    return model.eval().to(device)


def load_calibration(trained, variant, target):
    trained = Path(trained)
    meta = read_json(trained/variant/'model.json')
    receipt = read_json(trained/variant/'calibration.json')
    if (receipt.get('source') != 'validation' or receipt['checkpoint_sha'] != meta['best_sha'] or
            receipt['training_fingerprint'] != meta['fingerprint'] or
            receipt['cache_fingerprint'] != meta['identity']['settings']['cache_fingerprint'] or
            receipt['fingerprint'] != identity({k: v for k, v in receipt.items() if k != 'fingerprint'})):
        raise ValueError('Invalid validation calibration or checkpoint binding')
    points = [p for p in receipt['points'] if p['target'] == float(target)]
    if len(points) != 1:
        raise ValueError(f'No validation-calibrated operating point at target {target}')
    return receipt, points[0]


def fit(cache, output, variant, device='cuda:0'):
    cache, output = Path(cache), Path(output)
    precision()
    seed_everything(RECIPE10['seed'])
    config = config_for(variant)
    settings = read_json(output/'settings.json')
    data = Inputs(cache/'train', config, device)
    a = data.a
    tr, val, test = [np.flatnonzero(a['split'] == i) for i in range(3)]
    model = make_model(config).to(device)
    folder = output/variant
    folder.mkdir(parents=True, exist_ok=True)
    experiment = dict(variant=variant, config=config.to_dict(), recipe=RECIPE10,
                      version=read_json(output/'version.json'), settings=settings,
                      inputs_meta_sha=digest(output/'inputs_meta.json'))
    fingerprint = identity(experiment)

    def validate(m):
        z = predict_logits(m, data.batch, val)
        # Only validation rows may calibrate during checkpoint evaluation.
        fit_ = calibrate_lambda(predict_numpy(z), cost_matrix(a['prompt_length'][val]), settings['target_mean_k'])
        metric = evaluate(config, z, a, val, fit_['lam'])
        return dict(loss=metric['soft_bce'], mse=metric['mse'], deg_pct=metric['router']['deg_pct'],
                    gain_pct=metric['gain_vs_fixed_pct'], mean_k=metric['router']['mean_k'])

    done = train(folder, loss_name='soft_bce', model=model, batch_fn=data.batch, train_rows=tr,
                 train_targets=degradation(a['delta'][tr]), evaluate=validate, recipe=RECIPE10,
                 fingerprint=fingerprint, progress=lambda **event: print(variant, event, flush=True))
    meta = dict(identity=experiment, fingerprint=fingerprint, best=done['best'],
                best_sha=digest(folder/'checkpoints/best.pt'),
                parameters=parameter_report(model, config, data.vocab_size))
    atomic_json(folder/'model.json', meta)
    model = load_best(output, variant, device)
    val_logits = predict_logits(model, data.batch, val)
    points = []
    for target in settings['budget_targets']:
        point = calibrate_lambda(predict_numpy(val_logits), cost_matrix(a['prompt_length'][val]), target)
        point.pop('classes')
        points.append(point)
    calibration = dict(source='validation', points=points, validation_rows_sha=identity(val.tolist()),
                       checkpoint_sha=meta['best_sha'], training_fingerprint=fingerprint,
                       cache_fingerprint=settings['cache_fingerprint'])
    calibration['fingerprint'] = identity(calibration)
    atomic_json(folder/'calibration.json', calibration)
    main = next(p for p in points if p['target'] == settings['target_mean_k'])
    report = dict(meta=meta, history=done['history'], calibration=calibration)
    for split, rows in (('val', val), ('test', test)):
        z = val_logits if split == 'val' else predict_logits(model, data.batch, rows)
        report[split] = evaluate(config, z, a, rows, main['lam'])
        report[split]['operating_points'] = operating_points(config, z, a, rows, calibration)
        np.savez(folder/f'offline_{split}.npz', rows=rows, logits=z, d_hat=predict_numpy(z))
    from .profiling import profile_router
    report['profile'] = profile_router(model, data, test[:1])
    atomic_json(folder/'offline.json', report)


def route(cache, trained, output, variant, target=64, device='cuda:0'):
    """No calibration on official inputs. Budget drift is reported, never refit."""
    cache, trained, output = Path(cache), Path(trained), Path(output)
    precision()
    settings = read_json(trained/'settings.json')
    if read_json(cache/'independent_cache.json')['fingerprint'] != settings['cache_fingerprint']:
        raise ValueError('Official cache differs from the training experiment')
    model = load_best(trained, variant, device)
    calibration, point = load_calibration(trained, variant, target)
    data = Inputs(cache/'official', variant, device)
    logits = predict_logits(model, data.batch, np.arange(len(data.a['prompt_length'])))
    if logits.shape != (len(data.a['prompt_length']), 7) or not np.isfinite(logits).all():
        raise ValueError('Invalid official predictions')
    pred = predict_numpy(logits)
    classes = choose(pred, cost_matrix(data.a['prompt_length']), point['lam'])
    folder = output/variant
    folder.mkdir(parents=True, exist_ok=True)
    from internvl_router.config import K_VALUES
    mean_k = float(np.asarray(K_VALUES)[classes].mean())
    atomic_json(folder/'lambda.json', dict(source='validation', lam=point['lam'], target=float(target),
                validation_mean_k=point['mean_k'], official_mean_k=mean_k,
                budget_drift=mean_k-float(target), calibration_sha=digest(trained/variant/'calibration.json'),
                checkpoint_sha=calibration['checkpoint_sha']))
    np.savez(folder/'predictions.npz', logits=logits, d_hat=pred, classes=classes)
    print(variant, 'fixed validation lambda', point['lam'], 'official mean K', mean_k, flush=True)
    return classes

