"""Self-contained CPU replay script. Copy to the root of the export package."""
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent


def verify_files():
    # Integrity check before importing bundled code or loading tensors.
    for line in (ROOT/'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        expected, relative = line.split('  ', 1)
        file = ROOT / relative
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f'SHA256 mismatch: {relative}')


def main():
    verify_files()
    sys.path.insert(0, str(ROOT/'source'))
    import numpy as np
    import torch
    import yaml
    from deployment.highd_io import normalize, relative_xy, resample_50ms
    from model.pred_model import PredNet

    torch.set_num_threads(1)
    config = yaml.safe_load((ROOT/'config_resolved.yaml').read_text(encoding='utf-8'))
    stats = json.loads((ROOT/'norm_stats.json').read_text(encoding='utf-8'))
    if config['pred'].get('pretrained_model_path') is not None:
        raise ValueError('External pretrained model paths are forbidden')
    model = PredNet(config)
    state = torch.load(ROOT/'pred_state.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()

    with np.load(ROOT/'reference_inputs.npz', allow_pickle=False) as ref:
        mask, keys, centers = ref['mask'], ref['keys'], ref['center']
        inputs = normalize(ref['raw'], mask, stats)
        np.testing.assert_allclose(inputs, ref['normalized'], atol=1e-6, rtol=1e-6)
        np.testing.assert_array_equal(keys[:, 1], ref['slot_ids'][:, 0])
        np.testing.assert_array_equal(ref['slot_ids'] == 0, mask.all(axis=-1))
        np.testing.assert_array_equal(keys[:, 2, None]+np.arange(-70, 1, 5), ref['history_frames'])
    with np.load(ROOT/'reference_outputs.npz', allow_pickle=False) as ref:
        np.testing.assert_array_equal(keys, ref['keys'])
        expected = {k: ref[k] for k in ('z', 'relative', 'world', 'p2_world')}

    results = {}
    with torch.inference_mode():
        for batch in (1, 2, 5):
            outputs = []
            for start in range(0, len(keys), batch):
                x = torch.from_numpy(inputs[start:start+batch])
                missing = torch.from_numpy(mask[start:start+batch])
                outputs.append(model(x, missing).numpy())
            z = np.concatenate(outputs)
            local = relative_xy(z, stats)
            current = centers[:, None]
            actual = dict(z=z, relative=local, world=local+current,
                          p2_world=resample_50ms(local, 200)[:, :61]+current)
            results[batch] = {}
            for name, values in actual.items():
                if values.shape != expected[name].shape:
                    raise ValueError(f'Shape mismatch: {name}')
                diff = np.abs(values - expected[name])
                maximum = float(diff.max())
                results[batch][name] = maximum
                if not np.isfinite(maximum) or maximum >= (1e-4 if name == 'z' else 1e-3):
                    row = np.unravel_index(diff.argmax(), diff.shape)[0]
                    raise ValueError(f'{name}: {maximum} for sample {keys[row].tolist()}, B={batch}')
    print(json.dumps(dict(count=len(keys), cpu_torch=torch.__version__, max_abs_error=results)))


if __name__ == '__main__':
    main()
