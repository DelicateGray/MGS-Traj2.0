import io
import json
import pickle
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from highd import my_highd as hd
from highd.causal_features import REGIONS


class SplitTest(unittest.TestCase):
    def test_split_contract(self):
        val, test = [2,5,9,23,56,59], [3,6,10,24,57,60]
        split = {'train': sorted(set(range(1,61))-set(val+test)), 'val':val, 'test':test}
        hd.check_split(split,False)
        hd.check_split({'train':[1], 'val':[2]}, True)
        for train in (split['train'][:-1], split['train']+[2], split['train']+[1]):
            with self.assertRaises(ValueError):
                hd.check_split(dict(split, train=train),False)
        with self.assertRaises(ValueError):
            hd.check_split(split,True)

    def test_fit_train_only_and_round_trip(self):
        raw = torch.randn((7,11,40,6), generator=torch.Generator().manual_seed(2))*25
        missing = torch.rand((7,11,40), generator=torch.Generator().manual_seed(14)) < 0.15
        missing[:,0,:] = False
        missing[:,1:,15:] = True
        valid = raw[:,:,:15][~missing[:,:,:15]].double()
        mu, sd, n = hd.fit_train_history(raw, missing)
        self.assertEqual(n,len(valid))
        self.assertTrue(torch.equal(mu,valid.mean(0).float()))
        self.assertTrue(torch.equal(sd,valid.std(0,unbiased=False).float()))
        perturbed = raw.clone()
        perturbed[:,:,15:] *= 1e4
        perturbed[missing] = -1e6
        mu2, sd2, _ = hd.fit_train_history(perturbed, missing)
        self.assertTrue(torch.equal(mu,mu2) and torch.equal(sd,sd2))
        norm = hd.normalize_batch(raw,missing,mu,sd)
        self.assertEqual(torch.count_nonzero(norm[missing]),0)
        self.assertEqual(torch.count_nonzero(norm[:,0,15:,2:]),0)
        self.assertLess((norm[:,:,:15][~missing[:,:,:15]]*sd+mu-valid).abs().max(), 1e-3)
        self.assertLess((norm[:,0,15:,:2]*sd[:2]+mu[:2]-raw[:,0,15:,:2]).abs().max(), 1e-3)
        missing[0,0,16] = True
        with self.assertRaises(ValueError):
            hd.normalize_batch(raw,missing,mu,sd)
        with self.assertRaises(ValueError):
            hd.fit_train_history(raw*0,missing)


def write_raw(root, rid, perturb=False):
    """A pair of unsorted tracks with IDs out of order in the static metadata."""
    data = root / "data"
    data.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({"id":[rid], "frameRate":[25], "locationId":[1]}).to_csv(
        data/f"{rid:02d}_recordingMeta.csv",index=False)
    pd.DataFrame(dict(id=[47,21], initialFrame=[1,1], finalFrame=[201,201],
                      numFrames=[201,201], numLaneChanges=[int(perturb),0])).to_csv(
        data/f"{rid:02d}_tracksMeta.csv",index=False)
    chunks = []
    for tid in (47,21):
        f = np.arange(1,202)
        t = f/25
        changed = perturb & (f > 76)
        rows = pd.DataFrame(dict(id=tid, frame=f,
                                 x=tid*t**2 + tid + 500*changed, y=rid+t**3 + 15*changed,
                                 width=4., height=2., xVelocity=2*t*tid + 10*changed,
                                 yVelocity=3*t*t + 20*changed, xAcceleration=200*perturb,
                                 yAcceleration=40*perturb))
        for field in REGIONS:
            rows[field] = 0
        rows["precedingId"] = np.where(changed,0,68-tid)
        chunks.append(rows)
    pd.concat(chunks).sample(frac=1, random_state=42).to_csv(data/f"{rid:02d}_tracks.csv",
                                                             index=False)


def read_pickle(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


class CacheTest(unittest.TestCase):
    def test_readback_future_mutation_and_cache_guard(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            caches = []
            for variant in ("base","changed"):
                run = root/variant
                for rid in (1,2):
                    write_raw(run,rid,perturb=variant=="changed")
                dest = run/"cache"
                cfg = {"common":dict(smoke=True, raw_data_dir=str(run),
                                     data_dir=str(dest), split_file=str(run/"split.json"),
                                     window_stride_frames=200)}
                manifest = hd.DataSet(cfg).build_dataset()
                self.assertEqual(manifest,hd.DataSet(cfg).build_dataset())
                self.assertEqual(manifest["counts"],dict(train=2,val=2))
                self.assertEqual(len(json.loads((run/"raw_sha256.json").read_text())),6)
                self.assertFalse(any("test" in name for name in manifest["files"]))
                caches.append(dest)
                for i, part in enumerate(("train","val"),1):
                    pred = dest/"pred"
                    x,m = read_pickle(pred/f"{part}_loader.pkl").tensors
                    h,missing = read_pickle(dest/"rebuild"/f"{part}_loader.pkl").tensors
                    self.assertEqual(tuple(x.shape),(2,11,40,6))
                    self.assertTrue(torch.equal(x[:,:,:15],h) and torch.equal(m[:,:,:15],missing))
                    self.assertTrue(m[:,1:,15:].all() and not m[:,0].any())
                    self.assertEqual(h.untyped_storage().nbytes(),h.numel()*h.element_size())
                    metadata = read_pickle(pred/f"{part}_meta.pkl")
                    self.assertEqual([r["recordID"] for r in metadata],[i,i])
                    self.assertEqual([r["trackID"] for r in metadata],[21,47])
                    self.assertEqual([r["neighbor_ids"] for r in metadata],[[47],[21]])
                    self.assertEqual(metadata[0]["history_frames"],list(range(6,77,5)))
                    self.assertEqual(metadata[0]["future_frames"],list(range(81,202,5)))
                    if part == "val":
                        future = np.load(pred/"val_future.npy")
                        stats = metadata[0]["norm_stats"]
                        restored = x[:,0,15:,:2].numpy()*stats["pos_std"] + stats["pos_mean"]
                        np.testing.assert_allclose(restored,future[:,4::5],atol=1e-3)
                (dest/"sample_index.csv").write_text("corrupt")
                with self.assertRaises(ValueError):
                    hd.DataSet(cfg).build_dataset()
            # With frozen train statistics, changing f+1...f+125 must leave
            # even a full network evaluation invariant.
            from config import load_config
            from model.pred_model import PredNet
            cfg = load_config()
            cfg["common"].update(De=16, head_num=4)
            with torch.random.fork_rng(devices=[]):
                net = PredNet(cfg).eval()
            for part in ("train","val"):
                path = f"pred/{part}_loader.pkl"
                (x,m),(x2,m2) = [read_pickle(d/path).tensors for d in caches]
                self.assertTrue(torch.equal(x[:,:,:15],x2[:,:,:15]) and torch.equal(m,m2))
                self.assertFalse(torch.equal(x[:,0,15:],x2[:,0,15:]))
                with torch.no_grad():
                    y = net(x[:,:,:15],m[:,:,:15])
                    y2 = net(x2[:,:,:15],m2[:,:,:15])
                torch.testing.assert_close(y,y2,atol=0,rtol=0)
