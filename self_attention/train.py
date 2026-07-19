# This model is a self-attention neural network that embeds DNA sequences, 
# adds positional information, uses self-attention to learn relationships 
# between nucleotides across the entire sequence, and classifies the sequence 
# using a fully connected output layer.


# AIM: Learn self-attention from scratch by predicting whether a DNA sequence contains two motifs that are far apart.
# For example:
# ATG..............TAA  → class 1
# ATG..............CCC  → class 0
# CCC..............TAA  → class 0
# The key idea is that ATG needs to find TAA, even though they may be 15–20 bases apart. 

# The dataset defines the learning objective (e.g. sequences containing both ATG and TAA), 
# while the self-attention mechanism enables the model to discover for itself 
# which nucleotide positions and motifs should interact to solve that task.


import torch
from torch import nn
from torch.utils.data import DataLoader

from data import DNADataset

dataset = DNADataset()

loader = DataLoader(dataset, batch_size=32, shuffle=True)


class AttentionDNA(nn.Module):

    def __init__(self):

        super().__init__()


        # THE FIRST LAYER
        # Convert A/C/G/T into learned 16-dimensional vectors:
        self.embedding = nn.Embedding(4, 16)


        # THE SECOND LAYER
        # Learn a vector for each position (position 0, 1, 2, ..., 29).
        #
        # Unlike CNNs, attention has no built-in notion of order, so we
        # must explicitly tell the model where each nucleotide is.
        self.position = nn.Embedding(30, 16)
        # self.position doesn't process the output of self.embedding like a typical layer -
        # instead it creates position vectors, which are added to the nucleotide embeddings 
        # before the attention mechanism.


        # LAYERS 3,4 and 5
        # Three linear layers that create
        # the Query, Key and Value vectors.
        #
        # These are the heart of self-attention.
        # They all take the same input (x) but learn different weights, producing three different representations.
        self.query = nn.Linear(16, 16) # what am I looking for?
        self.key = nn.Linear(16, 16) # how should others match to me?
        self.value = nn.Linear(16, 16) # what information do I send if I'm selected?
        # Query + Key determine who communicates; Value is the message that is passed.

        # Query, Key and Value are three learned transformations of the same nucleotide embedding. 
        # In principle, we could pass the original embedding instead of Value, but learning a separate Value vector
        # gives the model more flexibility and usually improves performance.

        # We transform the embedding into a Query vector so the model can learn 
        # the best representation for finding relevant nucleotides. 
        # The original embedding describes the nucleotide, while the Query is specialized for searching.

        # By learning separate Query, Key, and Value projections, the model can specialize each one for its own job.


        # LAYER 6
        # Final classifier
        self.fc = nn.Linear(16, 2)
        # two classes:
        # class 0 → not both motifs present
        # class 1 → both ATG and TAA present


    def forward(self, x):

        # Create the position numbers:
        # [0, 1, 2, ..., 29]
        positions = torch.arange( # creates numbers that are simply the positions of the nucleotides: [0, 1, 2, 3, ..., 29]
            x.size(1), # x is input batch, shape is (batch_size, sequence_length) so x.size(1) returns number of nucleotides per sequence
            device=x.device # store this tensor on the same device as x
        )

        
        x = self.embedding(x)


        # Add the positional embeddings to the nucleotide embeddings.
        #
        # Now the model knows BOTH:
        # - which nucleotide
        # - where it is
        x = x + self.position(positions)


        # Create Query, Key and Value vectors for every nucleotide.
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)


        # Compute attention scores.
        # This computes the attention matrix, which tells the model: How much should each nucleotide pay attention to every other nucleotide in the sequence?
        # Every nucleotide compares itself with every other nucleotide.
        attention = torch.softmax( # Softmax converts each row of scores into probabilities that sum to 1
            # e.g. before softmax: [2.1, 0.5, -1.0], after softmax: [0.78, 0.17, 0.05] 
            # -- "For this nucleotide, pay 78% attention to position 0, 17% to position 1, and 5% to position 2."
            Q @ K.transpose(1, 2), # Q and K both have shape: (batch_size, 30, 16), transpose K to get (batch_size, 16, 30)
            # Q @ computes the similarity between every Query and every Key to answer "How well does the Query at position i match the Key at position j?"
            dim=-1
        )
        # The result has shape: (batch_size, 30, 30):
        #          Key 0   Key 1   ...   Key 29
        # Query 0     ?
        # Query 1     ?
        # ...
        # Query 29
        # Each Query and Key corresponds to one nucleotide position.

        # There are 1000 sequences and each sequence is 30 nucleotides long, so
        # for each sequence the model computes a 30 × 30 attention matrix, 
        # where every nucleotide can attend to every other nucleotide within that same sequence.


        # Combine information from all nucleotides using the attention weights:
        x = attention @ V # for each nucleotide compute a weighted average of all the Value vectors, using the attention weights
        # attention row: "take this much information from nucleotide 0, this much from nucleotide 1, and this much from nucleotide 2 etc."
        # for example:
        # Values:
        # V0 = [1,0]
        # V1 = [0,2]
        # V2 = [3,1]
        # 
        # If nucleotide 0 has attention weights [0.2, 0.3, 0.5], then its new representation becomes:
        # 0.2×V0 + 0.3×V1 + 0.5×V2 = 0.2×[1,0] + 0.3×[0,2] + 0.5×[3,1] = [1.7, 1.1]
        # 
        # [1.7, 1.1] is the new embedding (representation) of nucleotide 0,
        # enriched with information gathered from the nucleotides it attended to.
        # 
        # After this the original Q, K, and V are no longer needed!!
        # The model has produced a new set of embeddings (x), 
        # where each nucleotide now knows about the rest of the sequence. 
        # This updated x is what gets passed to the next layer.


        # Produce one vector for the entire DNA sequence by taking the average.
        # Now x has shape (batch_size, 30, 16) (30 nucleotides, each has a 16-dimensional, context-aware embedding).
        # Take average of the 30 embeddings, producing one 16-dimensional vector for the entire sequence:
        x = x.mean(dim=1) # We get 1 embedding representing the whole DNA sequence -- this single vector is then passed to x = self.fc(x).

        
        # Predict whether the sequence belongs to class 0 or class 1:
        x = self.fc(x)

        return x


model = AttentionDNA()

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

    losses.append(total_loss)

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
