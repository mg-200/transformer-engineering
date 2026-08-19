# This project introduces a canonical transformer encoder:
# Attention -> Residual -> LayerNorm -> FFN -> Residual -> LayerNorm

# Attention learns the relationships between nucleotides.
# The FFN and the rest of the Transformer block learn how to process those relationships into more informative representations.

import torch
from torch import nn
from torch.utils.data import DataLoader

from data import DNADataset


class TransformerDNA(nn.Module):

    def __init__(self):

        super().__init__()

        # SAME: DNA embedding
        self.embedding = nn.Embedding(4, 16)

        # SAME: positional embedding
        self.position = nn.Embedding(30, 16)

        # SAME: multi-head self-attention
        self.attention = nn.MultiheadAttention(
            embed_dim=16, num_heads=4, batch_first=True
        )

        # NEW: Layer normalization after attention
        self.norm1 = nn.LayerNorm(16)
        # to get a more consistent scale
        # FFN (like any neural network) learns more reliably if its inputs are on a reasonably consistent scale

        # NEW: Feed-Forward Network (FFN) -- FFN becomes one building block of a much larger architecture — the Transformer
        #!! separation of responsibilities — attention for communication, FFN for computation
        # Expands the representation from 16 → 64 → 16
        self.ffn = nn.Sequential(
            nn.Linear(16, 64),
            nn.ReLU(),  # rectified Linear Unit: if the number is negative → replace it with 0, positive → leave it unchanged
            nn.Linear(64, 16),
        )
        # After attention has gathered information from other nucleotides,
        # the FFN learns new combinations of the 16 learned features.
        # It temporarily expands the representation (16 → 64) to create
        # richer feature combinations then compresses it back to 16.

        # so e.g. attention discovers: "This nucleotide is part of an ATG...TAA pattern"
        # but FFN can learn feature combinations e.g. "ATG...TAA is useful only if the distance is about 12 nucleotides" or
        # "this motif is important only when there are lots of Gs nearby"
        # so - attention can bring information together, the FFN can process what was brought together

        # NEW: Second LayerNorm after the FFN
        self.norm2 = nn.LayerNorm(16)

        # SAME: final classifier
        self.fc = nn.Linear(16, 2)

    def forward(self, x):

        # SAME
        x = self.embedding(x)

        # SAME
        positions = torch.arange(x.size(1), device=x.device)

        # SAME
        x = x + self.position(positions)

        # SAME: multi-head self-attention
        attention_output, _ = self.attention(x, x, x)

        # NEW: Add the original representation back to the attention output
        x = (
            x + attention_output
        )  # keep the original nucleotide representation and add the information learned by multi-head attention

        # NEW: Layer normalization
        x = self.norm1(x)

        # NEW: Save the input to the FFN for the second residual connection
        residual = x  # saves a copy of x before it goes into the FFN

        # NEW: Feed-Forward Network
        x = self.ffn(x)

        # NEW:
        x = (
            residual + x
        )  # keep the original representation, then add all useful changes the FFN has learned

        # NEW: Second Layer normalization
        x = self.norm2(x)

        # SAME: mean pooling
        # Turn the 30 nucleotide representations into one representation for the whole sequence
        x = x.mean(dim=1)

        # SAME: final classifier
        x = self.fc(x)

        return x


# SAME
dataset = DNADataset()

loader = DataLoader(dataset, batch_size=32, shuffle=True)

model = TransformerDNA()

loss_fn = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

losses = []


# SAME: training loop
for epoch in range(20):

    total_loss = 0

    for x, y in loader:

        prediction = model(x)

        loss = loss_fn(prediction, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(loader)
    losses.append(average_loss)

    print(f"Epoch {epoch + 1}: " f"Loss = {average_loss:.4f}")


# SAME: plot training loss
import matplotlib.pyplot as plt

plt.plot(losses)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss")

plt.savefig("training_loss.png", dpi=300, bbox_inches="tight")

plt.show()

# Save the trained model
torch.save(
    {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": average_loss,
    },
    "transformer_model.pth"
)
