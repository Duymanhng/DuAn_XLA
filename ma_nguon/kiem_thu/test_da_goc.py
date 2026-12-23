"""Kiểm tra chia ngày/chọn mẫu đa góc, không cần tải PKLot thật."""
import unittest
from collections import Counter
from nhap_pklot_10000 import select,SPLITS
from huan_luyen_10000 import choose_train

class MultiCameraTests(unittest.TestCase):
    def test_select_10k(self):
        cameras=('UFPR04','UFPR05','PUCPR')
        rows=[dict(key=f'{c}-{d}-{i}',camera=c,date=f'2020-01-{d:02}',weather=('sunny','rainy')[i%2]) for c in cameras for d in range(1,21) for i in range(200)]
        chosen,seed=select(rows,10000)
        self.assertEqual(len(chosen),10000)
        self.assertEqual(len({r['key'] for r in chosen}),10000)
        days={}
        for r in chosen:
            self.assertEqual(days.setdefault(r['date'],r['split']),r['split'])
        for sp in SPLITS:
            self.assertEqual({r['camera'] for r in chosen if r['split']==sp},set(cameras))
        self.assertEqual([r['key'] for r in select(rows,10000)[0]],[r['key'] for r in chosen])
        with self.assertRaises(ValueError): select(rows,13000)

    def test_roi_train_cap(self):
        frames=[dict(camera=c,slots=[{'y':0},{'y':1},{'y':None}]) for c in ('UFPR04','UFPR05','PUCPR') for i in range(50)]
        pairs=choose_train(frames,120)
        self.assertEqual(len(set(pairs)),120)
        counts=Counter((frames[i]['camera'],frames[i]['slots'][j]['y']) for i,j in pairs)
        self.assertEqual(len(counts),6)
        self.assertEqual(set(counts.values()),{20})
        self.assertEqual(pairs,choose_train(frames,120))

if __name__=='__main__': unittest.main()
