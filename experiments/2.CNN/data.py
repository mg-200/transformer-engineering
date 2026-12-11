import random
import torch
from torch.utils.data import Dataset

VOCAB = {
    "A": 0,
    "C": 1,
    "G": 2,
    "T": 3,
}

DNA = ["A", "C", "G", "T"]


class DNADataset(Dataset):

    def __init__(self, n=1000, length=20):

        self.samples = []

        for _ in range(n):

            seq = [random.choice(DNA) for _ in range(length)]

            # NEW (relative to the FFNN project):
            # Half of the sequences are forced to contain the motif "ATG".
            # The label now depends on the presence of this motif,
            # rather than the number of A's.

            motif = ["A", "T", "G"]

            if random.random() < 0.5:
                pos = random.randint(0, length - 3)
                seq[pos:pos + 3] = motif
                y = 1
            else:
                y = 0

            encoded = [VOCAB[x] for x in seq]

            self.samples.append(
                (
                    torch.tensor(encoded),
                    torch.tensor(y)
                )
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]
