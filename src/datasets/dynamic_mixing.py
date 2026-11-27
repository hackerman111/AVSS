import random
from pathlib import Path

from src.datasets.avss_datatest import AVSSDataset


class DynamicMixingDataset(AVSSDataset):
    def __init__(self, *args, dynamic_mixing=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.dynamic_mixing = dynamic_mixing

        if not dynamic_mixing:
            self.source_pool = {}
            self.source_ids = []
            return

        pool = {}
        for record in self._index:
            id1, id2 = Path(record["mix"]).stem.split("_")
            pool.setdefault(id1, record["s1"])
            pool.setdefault(id2, record["s2"])

        self.source_pool = pool
        self.source_ids = sorted(pool)

    def __getitem__(self, ind):
        if not self.dynamic_mixing:
            return super().__getitem__(ind)

        id1, id2 = random.sample(self.source_ids, 2)
        s1 = self.load_audio(self.source_pool[id1])
        s2 = self.load_audio(self.source_pool[id2])

        length = min(s1.shape[-1], s2.shape[-1])
        s1, s2 = s1[..., :length], s2[..., :length]

        item = {
            "mix": s1 + s2,
            "mix_path": f"dynamic:{id1}_{id2}",
            "s1": s1,
            "s2": s2,
            "s1_path": self.source_pool[id1],
            "s2_path": self.source_pool[id2],
        }
        return self._apply_transforms(item)
