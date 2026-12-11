# This script generates a synthetic DNA classification dataset.
# It creates random DNA sequences, encodes nucleotides as integers (A=0, C=1, G=2, T=3),
# and assigns binary labels based on the proportion of adenine nucleotides.

# 1 means the sequence has many A's.

import random
import torch
from torch.utils.data import Dataset

# Convert DNA letters into numbers
VOCAB = {
    "A": 0,
    "C": 1,
    "G": 2,
    "T": 3,
}

DNA = ["A", "C", "G", "T"]


# Define a dataset
class DNADataset(Dataset):

    def __init__(self, n=1000, length=20):

        self.samples = []

        # Generate n random DNA sequences
        for _ in range(n):

            seq = [random.choice(DNA) for _ in range(length)]

            # Convert letters to numbers
            encoded = [VOCAB[x] for x in seq]

            # Count how many A's are present
            num_As = encoded.count(0)

            # Label:
            # 1 = many As
            # 0 = few As
            y = 1 if num_As > length // 4 else 0

            self.samples.append(
                (
                    torch.tensor(encoded),  # input sequence
                    torch.tensor(y)         # correct answer
                )
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]
