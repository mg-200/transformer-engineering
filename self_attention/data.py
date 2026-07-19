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

    def __init__(self, n=1000, length=30):

        # Increased sequence length from 20 to 30.
        # This allows the two motifs to be far apart,
        # making the task harder for a CNN.
        
        self.samples = []

        for _ in range(n):

            seq = [random.choice(DNA) for _ in range(length)]

            # Randomly decide whether to insert each motif.
            # The label will depend on BOTH motifs being present.
            
            has_atg = random.random() < 0.5
            has_taa = random.random() < 0.5

            # Insert the first motif ("ATG") at a random position.
            
            if has_atg:
                pos = random.randint(0, length - 3)
                seq[pos:pos + 3] = ["A", "T", "G"]

            # Insert the second motif ("TAA") at a random position.
            
            if has_taa:
                pos = random.randint(0, length - 3)
                seq[pos:pos + 3] = ["T", "A", "A"]

            # Class 1 only if BOTH motifs are present.
            # (previously the CNN project only looked for one motif (ATG))
            
            y = 1 if (has_atg and has_taa) else 0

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
