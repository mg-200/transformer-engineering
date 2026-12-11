# This model is a 1D convolutional neural network (CNN) that embeds DNA sequences, 
# detects local sequence motifs using convolutional filters, 
# aggregates the strongest motif signals via global max pooling, 
# and classifies the sequence with a fully connected output layer.

# The aim of this project is to classify DNA sequences based on whether they contain a specific motif (ATG).

import torch
from torch import nn
from torch.utils.data import DataLoader

from data import DNADataset

dataset = DNADataset()

loader = DataLoader(dataset, batch_size=32, shuffle=True)


class MotifCNN(nn.Module):

    def __init__(self):

        super().__init__()


        # THE FIRST LAYER
        self.embedding = nn.Embedding(4, 16)


        # THE SECOND LAYER
        # A 1D convolution replaces the simple averaging step.
        # It learns to detect short DNA patterns (motifs).
        self.conv = nn.Conv1d(
            in_channels=16, # each nucleotide is represented by a 16-dimensional embedding
            out_channels=32, # the layer learns 32 different motif detectors (filters)
            kernel_size=3 # each filter looks at 3 consecutive nucleotides at a time (e.g. ATG)
        ) # So this layer learns 32 different patterns of length 3 that are useful for classification.


        # THE THIRD LAYER
        # Adds a non-linear activation after the convolution.
        self.relu = nn.ReLU() # Rectified Linear Unit (ReLU) activation layer
        # It applies the function:
        # if x > 0:
        # x
        # else:
        # 0
        # Its purpose is to introduce non-linearity, 
        # allowing the network to learn more complex patterns than a purely linear model.


        # THE FOURTH LAYER
        # A fully connected layer.
        # The convolution now outputs 32 features,
        # so the linear layer expects 32 inputs.
        self.fc = nn.Linear(32, 2)
        # Its job is to take the 32 features produced by the CNN 
        # and convert them into 2 output scores (one for each class).


    def forward(self, x):

        x = self.embedding(x)


        # Conv1D expects: (batch, channels, sequence_length),
        # whereas the embedding produces:
        # (batch, sequence_length, embedding_dimension).
        # Channels = embedding dimension = 16
        x = x.transpose(1, 2)
        # Before: (32, 20, 16)
        # After:  (32, 16, 20)


        # Apply the convolution to detect motifs.
        x = self.conv(x)
        # The convolution slides a window of 3 nucleotides (kernel_size=3) along the sequence.
        # Each filter learns a different motif. More filters mean the model can learn more patterns, 
        # but it also has more parameters to train.


        # Apply a ReLU activation.
        x = self.relu(x)


        # Instead of averaging across the sequence,
        # keep the strongest activation for each learned motif.
        x = x.max(dim=2).values
        # Take the maximum value across the 18 positions for each filter.
        # 18 because kernel_size=3 and a sequence of length 20 has these possible starting positions: 0 1 2 3 ... 17 (18 positions in total)
        # shape before: (batch_size, 32, 18)
        # shape now: (batch_size, 32)


        x = self.fc(x)
        # Take the 32 features from the CNN and produce 2 output scores (one for each class).
        # The 2 classes are:
        # Class 0: the DNA sequence does not contain the ATG motif.
        # Class 1: the DNA sequence does contain the ATG motif.

        return x
 

model = MotifCNN()

loss_fn = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


losses = [] # to make a plot

for epoch in range(20):

    total_loss = 0

    for x, y in loader:

        prediction = model(x)

        loss = loss_fn(prediction, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    losses.append(total_loss) # to make a plot
    print(epoch, total_loss)


# Plot:
import matplotlib.pyplot as plt

plt.figure(figsize=(6, 4))
plt.plot(losses, marker="o")
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("Training Loss vs Epoch")
plt.grid(True)
plt.savefig("training_loss.png", dpi=300, bbox_inches="tight")
plt.show()
