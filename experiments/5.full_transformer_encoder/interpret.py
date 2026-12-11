import torch
import matplotlib.pyplot as plt

from train import TransformerDNA

# =========================================================
# 1. LOAD THE TRAINED MODEL
# =========================================================

# Create a new Transformer with the same architecture as the model from the transformer project (project 5):
model = TransformerDNA()


# Load the saved model checkpoint
checkpoint = torch.load("transformer_model.pth", weights_only=False)


# Load the learned weights into the model
model.load_state_dict(checkpoint["model_state_dict"])


# We are analysing the model, not training it.
# This turns off training-specific behaviour:
model.eval()


# =========================================================
# 2. PRINT TRAINING INFORMATION
# =========================================================

print("\nProject 5 model loaded successfully.")

print(f"Final training loss: " f"{checkpoint['loss']:.4f}")

# =========================================================
# 3. INSPECT LEARNED NUCLEOTIDE EMBEDDINGS
# =========================================================

letters = ["A", "C", "G", "T"]


print("\nLearned nucleotide embeddings:\n")


for i, letter in enumerate(letters):

    # Get the 16-dimensional embedding
    embedding = model.embedding.weight[
        i
    ]  # What did the model's A/C/G/T embeddings end up looking like after training?

    print(f"{letter}:")
    print(embedding)  # these are final learned embeddings
    print()
# 4 vectors total - because the model learns a general representation for the token A, for the token G etc.
# If the training data contains 10,000 A's, we don't create 10,000 different embedding vectors. Every A starts with the same learned A vector.
# This is exactly why we add position embeddings afterwards: the two A's initially have the same vector, but position information tells the model which A is where,
# then attention can make them different based on their surrounding sequence.
# So there is one 16-number embedding for each letter before training, and those same four embeddings have learned values after training.


# =========================================================
# 4. VISUALISE THE LEARNED EMBEDDINGS
# =========================================================

# Get all four nucleotide embeddings at once.
# Shape: 4 nucleotides × 16 dimensions

embeddings = model.embedding.weight.detach()

# Convert the tensor into a NumPy array so matplotlib can plot it.
embedding_matrix = embeddings.numpy()


plt.figure(figsize=(10, 4))


plt.imshow(embedding_matrix, aspect="auto")


plt.xticks(range(16), range(1, 17))

plt.yticks(range(4), letters)


plt.xlabel("Embedding dimension")

plt.ylabel("Nucleotide")

plt.title("Learned Nucleotide Embeddings")


plt.colorbar(label="Embedding value")


plt.tight_layout()


plt.savefig("learned_embeddings.png", dpi=300, bbox_inches="tight")


plt.show()

# Heatmaps are particularly useful when having a small vocabulary to inspect the actual embedding matrix.
# For large vocabularies PCA, UMAP are commonly used to reduce hundreds of dimensions down to 2D and see whether related tokens cluster together.
# This heatmap is showing the embedding layer only!!

# =========================================================
# 5. CREATE AN EXAMPLE DNA SEQUENCE
# =========================================================

# Deliberately include an ATG ... TAA pattern to inspect how the model processes a sequence containing the pattern.

sequence = "CCCATGCCCCCCCCCCCCCTAA"


print("\nSequence:")
print(sequence)


# Convert each nucleotide into its integer representation.

vocab = {  # tell PyTorch which integer represents each nucleotide before the embedding layer looks it up
    "A": 0,
    "C": 1,  # C → 1 → [16 learned numbers]
    "G": 2,  # G → 2 → [16 learned numbers] etc
    "T": 3,
}

# Convet CCCATG...TAA to 2 2 2 0 3 2 ... 3 0 0:
encoded = [vocab[base] for base in sequence]


# Convert the sequence (those numbers) into a PyTorch tensor that we can feed into the model.
# After encoding: [2, 2, 2, 0, 3, 2, ...], the shape is just 'sequence length',
# but the Transformer expects the input to have two dimensions: batch × sequence length
# The extra [] around encoded creates a batch containing one sequence:
# [
#    [2, 2, 2, 0, 3, 2, ...]
# ]

x = torch.tensor(
    [
        encoded
    ],  # here add a batch dimension because the model expects it (it was designed to work with batches of sequences, even if we're currently giving it only one)
    dtype=torch.long,
)


# =========================================================
# 6. GET THE INITIAL EMBEDDINGS
# =========================================================

# do not calculate gradients because we are only analysing the trained model:
with torch.no_grad():

    # Convert nucleotide IDs into 16-dimensional vectors.
    # Meaning take every nucleotide in this particular sequence and look up its learned 16-number vector:
    embedded = model.embedding(x)

print("\nShape of embedded sequence:")
print(embedded.shape)

# and the 16-number vector for every nucleotide in CCCATG...TAA is:
# print(embedded)
# C → [16 numbers]
# C → [16 numbers]
# C → [16 numbers]
# A → [16 numbers]
# ...


# =========================================================
# 7. ADD POSITION INFORMATION
# =========================================================

# Create position numbers:
# 0, 1, 2, ..., sequence_length - 1

positions = torch.arange(x.size(1), device=x.device)  # the sequence length
# print(positions)

with torch.no_grad():

    # Turn each position into a 16-dimensional positional embedding.
    position_embeddings = model.position(positions)
    # print(position_embeddings)
    # position 0  → [16 numbers]
    # position 1  → [16 numbers]
    # position 2  → [16 numbers]
    # ...
    # position 29 → [16 numbers]

    # Add nucleotide information and position information.
    x_with_position = embedded + position_embeddings
    # print(x_with_position)


print("\nShape after adding position information:")
print(
    x_with_position.shape
)  # so we haven't increased the vector, just adding two 16-number vectors together, producing another 16-number vector


# =========================================================
# 8. RUN MULTI-HEAD SELF-ATTENTION
# =========================================================

# Let the nucleotides interact with each other using the multi-head self-attention from Project 5.
# The same idea as in Project 4, attention asks: "For each nucleotide, which other nucleotides in this sequence are important to it?"
with torch.no_grad():

    (
        attention_output,
        attention_weights,
    ) = model.attention(  # attention_output = the new representation produced by attention
        x_with_position, x_with_position, x_with_position  # Query  # Key  # Value
    )
# Attention has looked at the whole sequence and allowed each nucleotide to gather information from other positions.
# attention_weights contains the attention scores showing where each nucleotide is looking.

print("\nAttention output shape:")
print(attention_output.shape)


print("\nAttention weights shape:")
print(attention_weights.shape)
# the attention matrix is approximately: 22 × 22 because every nucleotide can potentially attend to every other nucleotide.
# Self-attention can look across the whole sequence!!


# =========================================================
# 9. VISUALISE THE ATTENTION MATRIX
# =========================================================

# attention_weights[0] - the first example in the batch
# (since this batch contains only one sequence, [0] gives the actual DNA sequence's attention matrix)

attention_matrix = attention_weights[0].detach().numpy()


plt.figure(figsize=(8, 7))


plt.imshow(attention_matrix, aspect="auto")


plt.xlabel("Key position")

plt.ylabel("Query position")


plt.title("Self-Attention Matrix")


plt.colorbar(label="Attention weight")


plt.tight_layout()


plt.savefig("attention_matrix.png", dpi=300, bbox_inches="tight")


plt.show()

# The heatmap's:
# rows = Query positions
# columns = Key positions
# colour = attention weight
# So if e.g. column 14 is yellow in row 5, it means:
# The nucleotide at position 5 is paying relatively strong attention to the nucleotide at position 14.


# =========================================================
# 10. APPLY THE FIRST RESIDUAL CONNECTION
# =========================================================

# x_with_position = what each nucleotide is + where it is (before attention)
# attention_output = information each nucleotide gathered from other positions
# Add them together: original information + information gathered by attention -> x_after_attention

with torch.no_grad():

    x_after_attention = x_with_position + attention_output

# =========================================================
# 11. APPLY LAYER NORMALISATION
# =========================================================

# Apply the LayerNorm layer:

with torch.no_grad():

    x_after_norm1 = model.norm1(x_after_attention)


print("\nShape after LayerNorm:")

print(x_after_norm1.shape)


# =========================================================
# 12. PASS THROUGH THE FFN
# =========================================================
# The FFN performs: 16 → 64 → 16
# and contains ReLU between the two linear transformations.

with torch.no_grad():

    ffn_output = model.ffn(x_after_norm1)

print("\nShape after FFN:")

print(ffn_output.shape)

# =========================================================
# 13. APPLY THE SECOND RESIDUAL CONNECTION
# =========================================================

# This is another residual connection, just like Step 10.
# original representation + information transformed by FFN -> x_after_ffn

with torch.no_grad():

    x_after_ffn = x_after_norm1 + ffn_output

# =========================================================
# 14. APPLY THE SECOND LAYER NORMALISATION
# =========================================================

# The second LayerNorm from the transformer project (self.norm2 = nn.LayerNorm(16)):

with torch.no_grad():

    x_final = model.norm2(x_after_ffn)


print("\nFinal Transformer representation shape:")

print(x_final.shape)

# =========================================================
# 15. FOLLOW ONE NUCLEOTIDE THROUGH THE TRANSFORMER
# =========================================================

# Let's choose nucleotide position 5.
# This will allow to see how its 16-dimensional representation changes throughout the network.

position_to_inspect = 5


print(f"\nInspecting position " f"{position_to_inspect}")

print(f"Nucleotide: " f"{sequence[position_to_inspect]}")


print("\nOriginal embedding:")

print(embedded[0, position_to_inspect])


print("\nAfter adding position information:")

print(x_with_position[0, position_to_inspect])


print("\nAfter attention + residual:")

print(x_after_attention[0, position_to_inspect])


print("\nAfter LayerNorm:")

print(x_after_norm1[0, position_to_inspect])


print("\nAfter FFN:")

print(ffn_output[0, position_to_inspect])


print("\nFinal representation:")

print(x_final[0, position_to_inspect])


# =========================================================
# 16. COMPARE THE REPRESENTATION BEFORE AND AFTER
# =========================================================

# Plot the original embedding against the final
# Transformer representation for a selected nucleotide.

original_vector = embedded[0, position_to_inspect].detach().numpy()


final_vector = x_final[0, position_to_inspect].detach().numpy()


plt.figure(figsize=(10, 4))


plt.plot(range(1, 17), original_vector, marker="o", label="Original embedding")


plt.plot(range(1, 17), final_vector, marker="o", label="Final representation")


plt.xlabel("Embedding dimension")

plt.ylabel("Value")


plt.title(
    f"Representation of nucleotide "
    f"{position_to_inspect} "
    f"({sequence[position_to_inspect]})"
)


plt.legend()


plt.tight_layout()


plt.savefig("representation_before_after.png", dpi=300, bbox_inches="tight")


plt.show()

# =========================================================
# 17. SUMMARY
# =========================================================

print("\nInterpretation complete.")

print("\nFiles created:")

print("- learned_embeddings.png")

print("- attention_matrix.png")

print("- representation_before_after.png")
