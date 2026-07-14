# This script defines and trains a feed-forward neural network (FFNN) comprising an embedding layer, 
# a mean pooling operation, and a linear classification layer.

# The model is learning:
# AAAAAAAAAAAA
# → class 1
# versus
# CGTGCTGCTGCT
# → class 0

import torch
from torch import nn
from torch.utils.data import DataLoader

from data import DNADataset

# Load the dataset - create the 1000 DNA examples.
dataset = DNADataset()
# This contains:
# DNA sequence       answer
#
# A C G T A G        1
# T C G A T A        0


# Feed the data to the model in batches of 32
loader = DataLoader(dataset, batch_size=32, shuffle=True) # 32 DNA sequences at a time.

# Define the neural network
class TinyDNA(nn.Module):

    def __init__(self):
        super().__init__()

        # THE FIRST LAYER
        # Learn a 16-number vector for A, C, G and T
        self.embedding = nn.Embedding(4, 16) # an embedding layer, 4 possible tokens, each becomes 16 numbers
        # Each DNA letter (A, C, G, T) is converted into a learned 16-dimensional vector (an embedding), 
        # because neural networks work better with continuous numerical representations that they can adjust 
        # and learn from. Learned because the 16 numbers are not meaningful initially; 
        # the network changes them during training.

        # After the embedding layer, one DNA sequence like A C G T, becomes like:
        #[
        # [0.2, -0.5, ..., 1.1],   # A
        # [-0.1, 0.7, ..., 0.4],   # C
        # [1.3, -0.8, ..., 0.1],   # G
        # [0.5, 0.3, ..., -0.2]    # T
        #]
        # Each nucleotide is now represented by 16 numbers.


        # THE SECOND LAYER
        # a fully connected layer
        # Convert that vector (16 numbers) into two outputs:
        # class 0 or class 1
        self.fc = nn.Linear(16, 2) # classifier
        # inside - two learnable objects, a matrix of weights W and bias b.
        # output = input × W + b
        # W and b are random initially

    def forward(self, x):
        # This defines what should happen when data passes through the model.

        # Convert DNA letters into learned vectors
        x = self.embedding(x) # each intiger becomes 16 numbers

        # Average across the whole DNA sequence - the classifier (nn.Linear) expects only one vector
        x = x.mean(dim=1) # 20 vectors become one vector
        # (32,20,16) becomes (32,16).

        # Predict the class
        x = self.fc(x)
        # (32,16) becomes (32,2).
        # Each sequence now has score0, score1.
        # One prediction per sequence, each prediction has 2 scores.

        return x 


# create an object of the TinyDNA class:
model = TinyDNA() # this randomly initialized weights for both layers - nothing has been trained or predicted yet.


# Create the loss function object.
# Correct prediction → small loss (good)
# Wrong prediction → large loss (bad)
loss_fn = nn.CrossEntropyLoss()
# e.g. if model predicted [-1.2, 2.8] (Score for class 0 = -1.2, Score for class 1 = 2.8) and
# the true label was 1 then since class 1 has the higher score, the loss will be small.


# Create an optimizer to update the model's learnable parameters after each training step:
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
# Adam → the optimization algorithm.
# lr=0.001 → learning rate, controls how large each update is.

# Train
for epoch in range(20): # 20 epochs (epoch = a complete run through the training dataset)

    total_loss = 0 # Store the total error for this epoch, it is reset to zero at the beginning of every epoch

    for x, y in loader: # Loop through the training data in batches.

        # MAKE PREDICTION
        prediction = model(x) # Send the input data through the neural network.

        # CALCULATE ERROR
        loss = loss_fn(prediction, y) # Calculate how wrong the prediction was.
        # Lower loss means the model is doing better.

        # CALCULATE GRADIENTS & ADJUST WEIGHTS
        optimizer.zero_grad()  # clear old gradients
        loss.backward()        # compute gradients = backpropagation
        optimizer.step()       # update the model's weights using the gradients

        # Backpropagation does not change weights, it only calculates gradients. The optimizer performs the update.
        # The learning rate controls how big of a step the model takes when adjusting weights according to the calculated gradient.

        total_loss += loss.item() # Add the current batch's loss to the total loss.
        # loss is a PyTorch tensor, loss.item() converts it to a normal Python number.

    print(epoch, total_loss)

    # In each epoch the model sees the same training data again but with improved weights.
