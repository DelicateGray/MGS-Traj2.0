"""No files, weights, CUDA or training needed."""
import unittest

import numpy as np

from highd import causal_features as causal


def make_track(start=1, end=201, dx=0, direction=1, missing=()):
    f = np.setdiff1d(np.arange(start, end + 1), missing)
    t = f / 25
    data = np.column_stack((f, dx + direction * (20*t + t*t), 2*t, t*0+4, t*0+2,
                            direction * (20+2*t), 2+0*t))
    return causal.Track(data, np.zeros((len(f), 8), dtype=np.int64))


class CausalTest(unittest.TestCase):
    def test_windows_and_discontinuity(self):
        for n, expected in ((200, []), (201,[0]), (401,[0,200])):
            self.assertEqual(list(causal.window_starts(np.arange(n))), expected)
        self.assertEqual(list(causal.window_starts(np.delete(np.arange(402), 200))), [200])
        with self.assertRaises(ValueError):
            causal.window_starts(np.array([1,2,2,4]))
        with self.assertRaises(ValueError):
            make_track(missing=(20,)).history(76)

    def test_origin_sign_and_time(self):
        for direction in (-1, 1):
            motion = make_track(direction=direction).data
            history, origin = causal.target_history(motion[:76])
            np.testing.assert_allclose(origin, motion[75,1:3]+[2,1])
            self.assertEqual(history.shape, (15,6))
            np.testing.assert_array_equal(history[-1,:2], [0,0])
            np.testing.assert_allclose(history[:,4], 2*direction)
            np.testing.assert_array_equal(history[:,5], 0)
            shifted = motion.copy()
            shifted[:,1:3] += (1000,-800)
            history2, origin2 = causal.target_history(shifted[:76])
            np.testing.assert_allclose(history2, history)
            np.testing.assert_allclose(origin2 - origin, [1000, -800])
            label = causal.target_labels(motion[76:], 76, origin)
            self.assertEqual(label.shape, (25,2))
            np.testing.assert_allclose(label[[0,-1]], motion[[80,200],1:3]+[2,1]-origin)
            with self.assertRaises(ValueError):
                causal.target_labels(motion[76:], 75, origin)

    def test_future_and_short_history(self):
        def sample(end, perturb):
            record = {1: make_track(end=end), 2: make_track(end=end, dx=6)}
            record[1].relations[5:30,2] = 2
            record[1].relations[52:76,3] = 3  # 24 observations cannot qualify
            record[3] = make_track(end=end, dx=-17)
            if perturb:
                for track in record.values():
                    track.data[76:,1:] += 50
                    track.relations[76:,:] = 3
            return causal.build_history(record,1,76)
        expected = sample(76,False)
        self.assertEqual(expected[3],[2])
        for actual in (sample(201,False), sample(201,True)):
            for i in range(3):
                np.testing.assert_array_equal(actual[i],expected[i])
            self.assertEqual(actual[3:],expected[3:])

    def test_missing_segments_absolute_frames(self):
        record = {1:make_track(start=11,end=211),2:make_track(dx=10),
                  3:make_track(start=40,dx=-10),4:make_track(dx=5,missing=(44,))}
        record[1].relations[5:76,:3] = (2,3,4)
        h, mask, _, ids, _ = causal.build_history(record,1,86)
        self.assertEqual(ids,[2,3,4])
        self.assertFalse(mask[:2].any())
        self.assertTrue(mask[2,:6].all())   # first valid frame 46, lag at 41
        self.assertFalse(mask[2,6:].any())
        self.assertTrue(mask[3,:7].all())   # reappears 45, first valid 51
        self.assertFalse(mask[3,7:].any())
        np.testing.assert_allclose(h[:4,-1,0],[0,10,-10,5])
        self.assertTrue(mask[4:].all())
        self.assertTrue((h[mask] == 0).all())
        record[1].relations[:] = 0
        self.assertTrue(causal.build_history(record,1,86)[1][1:].all())

    def test_quota_and_stable_sort(self):
        record = {i:make_track(dx=i) for i in range(1,16)}
        rel = record[1].relations
        for j in range(7):
            rel[5:30,j] = j*2 + 3
            rel[30:55,j] = j*2 + 2
        rel[5:76,7] = 3
        rel[55,0] = 3
        _,_,_,ids,counts = causal.build_history(record,1,76)
        self.assertEqual(ids,[3,2,4,5,6,7,8,9,10,11])
        self.assertEqual((counts['candidates'], counts['kept'], counts['dropped']), (14,10,4))
