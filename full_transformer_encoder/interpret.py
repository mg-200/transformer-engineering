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

