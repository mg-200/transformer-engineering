# Multi-Head Self-Attention Network

# This project aims to extend the single-head self-attention network into a multi-head self-attention network, 
# replacing the manually computed attention with PyTorch’s learnable nn.MultiheadAttention layer. 
# This allows the model to learn multiple types of relationships between nucleotide positions in parallel, 
# while retaining the positional embeddings and fully connected classifier from Project 3.


# New compared with Project 3 (the "self_attention" folder):
# - uses PyTorch's built-in MultiheadAttention layer
# - learns several attention patterns (heads) simultaneously


import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import DNADataset


class MultiHeadDNA(nn.Module):

    def __init__(self):
        super().__init__()

        # LAYER 1 (same)
        self.embedding = nn.Embedding(4, 16)

        # LAYER 2 (same)
        self.position = nn.Embedding(30, 16)


        # Multi-head self-attention
        #
        # embed_dim = size of each embedding (16)
        # num_heads = number of independent attention heads
        #
        # each head learns different relationships between nucleotide positions
        self.attention = nn.MultiheadAttention(
            embed_dim=16,
            num_heads=4,
            batch_first=True
        )

        # LAYER 4 (same)
        self.fc = nn.Linear(16, 2)


    def forward(self, x):

        # Nucleotide embeddings
        x = self.embedding(x)

        # Position embeddings
        positions = torch.arange(
            x.size(1),
            device=x.device
        )

        x = x + self.position(positions)


        # PyTorch automatically creates Query, Key and Value internally.
        # Query = x
        # Key   = x
        # Value = x
        x, _ = self.attention(
            x,
            x,
            x
        )


        # Average all nucleotide embeddings (same as project 3):
        x = x.mean(dim=1)

        # Same classifier
        x = self.fc(x)

        return x


dataset = DNADataset()

loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True
)

model = MultiHeadDNA()

loss_fn = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

losses = []

for epoch in range(20):

    total_loss = 0

    for x, y in loader:

        prediction = model(x)

        loss = loss_fn(prediction, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    # In project 3 the plot was: one point = sum of all batch losses in that epoch,
    # here one point = average batch loss in that epoch (it's more interpretable and independent of the number of batches):
    average_loss = total_loss / len(loader)
    losses.append(average_loss)

    print(
        f"Epoch {epoch+1}: "
        f"Loss = {average_loss:.4f}"
    )


import matplotlib.pyplot as plt

plt.plot(losses)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss")
plt.savefig("loss.png")
plt.close()
