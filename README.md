# Transformers from scratch

This repository documents my journey of understanding and experimenting with the Transformer architecture from first principles. The goal was to develop an implementation-level understanding of how each component works. 


## Table of Contents

- [Architecture progression](#architecture-progression)
- [Tools](#tools)
- [Implementation details](#implementation-details)
  - [1. Revisiting the basics: Feed-Forward Neural Networks (FFNN)](#1-revisiting-the-basics-feed-forward-neural-networks-ffnn)
  - [2. Convolutional Neural Network (CNN)](#2-convolutional-neural-network-cnn)
  - [3. A single-layer self-attention NN](#3-a-single-layer-self-attention-nn)
  - [4. Multi-head self-attention network](#4-multi-head-self-attention-network)
  - [5. Full transformer encoder](#5-full-transformer-encoder)
- [Transformer interpretation](#transformer-interpretation)
- [Important limitation](#important-limitation)
- [Acknowledgements](#acknowledgements)

---

## Architecture progression

I progressively built a DNA sequence model from a feed-forward network → CNN → self-attention → multi-head self-attention → Transformer encoder, learning how each architectural change enables increasingly complex sequence representations. I learned how nucleotide embeddings represent A/C/G/T as learned vectors, how positional embeddings provide sequence order, how self-attention allows nucleotides at different positions to interact, and how multi-head attention, residual connections, LayerNorm and feed-forward networks work together within a Transformer encoder.

<br>

![Alt text](workflow.png)

<br>

| Project | Architecture         | What I learned                                                                                                      |
| ------- | -------------------- | ------------------------------------------------------------------------------------------------------------------- |
| 1       | Feed-forward NN      | Learning a simple sequence-level rule (counting how many A's are present)                                                                              |
| 2       | CNN                  | Detecting local sequence patterns                                                                            |
| 3       | Self-attention       | Modelling relationships between distant nucleotide positions                                                                   |
| 4       | Multi-head attention | Learning multiple attention patterns in parallel                                                                    |
| 5       | Transformer encoder  | Combining attention, positional information, FFN, residual connections and LayerNorm into a complete sequence model |

<br>

## Tools
- PyTorch
- Python3
- NumPy
- Matplotlib
- Black (code formatting)

<br>

## Implementation details

The five experiments progressively introduce neural network architectures for DNA sequence classification. Each stage builds on the previous one, introducing new ways to learn patterns and relationships between nucleotide positions, from simple feed-forward networks to a full Transformer encoder.

### 1. Revisiting the basics: Feed-Forward Neural Networks (FFNN)

**Objective**

The aim of the model is to classify synthetic DNA sequences into one of two classes based on the number of adenine (A) nucleotides they contain. 

**Implementation**

- ```data.py```: This script generates a synthetic DNA classification dataset. It creates random DNA sequences, encodes nucleotides as integers (A=0, C=1, G=2, T=3) and assigns binary labels based on the proportion of adenine nucleotides.
  
- ```train.py```: This script defines and trains a feed-forward neural network (FFNN) comprising an embedding layer, a mean pooling operation, and a linear classification layer. 

---

### 2. Convolutional Neural Network (CNN)

**Objective**

The aim of this project is to classify DNA sequences based on whether they contain a specific motif (ATG). The model must learn that the order of nucleotides matters, not just their overall frequency.

**Implementation**

- ```data.py```: This script generates a DNA dataset similar to the ```FFNN``` model, however here half of the sequences are forced to contain the motif "ATG".
  
- ```train.py```: This model is a 1D convolutional neural network (CNN) that embeds DNA sequences, detects local sequence motifs using convolutional filters, aggregates the strongest motif signals via global max pooling, and classifies the sequence with a fully connected output layer.

---

### 3. A single-layer self-attention NN

**Objective**

The aim is to learn self-attention from scratch by predicting whether a DNA sequence contains two motifs that are far apart. The key idea is that motif1 (ATG) needs to "find" motif2 (TAA), even though they may be 15–20 bases apart.

**Implementation**

- ```data.py```: Compared with the CNN project, the dataset was redesigned to classify DNA sequences based on the presence of two independent motifs (ATG and TAA) distributed across a longer sequence, introducing a long-range dependency that motivates the use of a self-attention architecture.
  
- ```train.py```: This model is a self-attention neural network that embeds DNA sequences, adds positional information, uses self-attention to learn relationships between nucleotides across the entire sequence, and classifies the sequence using a fully connected output layer.

---

### 4. Multi-head self-attention network

**Objective**

This project aims to improve on the single-head self-attention model by using multiple attention heads, allowing the network to learn different types of relationships between nucleotide positions simultaneously. It replaces the manually implemented attention with PyTorch’s nn.MultiheadAttention.

**Implementation**

- ```data.py```: Exactly the same as ```data.py``` in the ```3. A single-layer self-attention NN``` project, see ```3.self_attention``` folder.

- ```train.py```: Two changes compared with project 3 (the ```3.self_attention``` folder): the model now uses PyTorch's built-in MultiheadAttention layer and learns several attention patterns ("heads") simultaneously. Everything else remained the same.

---

### 5. Full transformer encoder

**Objective**

This project introduces a full Transformer encoder allowing the model to further process and refine the context learned through attention before making a prediction.

**Implementation**

- ```data.py```: Exactly the same as ```data.py``` in the ```3. A single-layer self-attention NN``` project, see ```3.self_attention``` folder.
- ```train.py```: The standalone multi-head self-attention network is replaced with a complete Transformer encoder block by adding residual connections, layer normalisation, and a Feed-Forward Network.
- ```interpret.py```: The aim is to analyse the trained Transformer by inspecting its learned embeddings, attention patterns and intermediate representations to understand what the model has learned from the DNA sequences.

**Training**

The model was trained on 1,000 synthetic DNA sequences over 20 epochs.

<p align="center">
<img src="experiments/5.full_transformer_encoder/training_loss.png" width="500">
</p>

## Transformer interpretation

The `interpret.py` script loads the trained model checkpoint and examines its learned representations and intermediate computations.

**1. Learned nucleotide embeddings**

The trained 16-dimensional embeddings for A, C, G and T are extracted and visualised as a heatmap.

<p align="center">
<img src="experiments/5.full_transformer_encoder/learned_embeddings.png" width="700">
</p>

**2. Self-attention patterns**

A constructed DNA sequence containing `ATG` and `TAA` is passed through the trained model to inspect attention weights between sequence positions. The heatmap displays attention averaged across the four heads.

<p align="center">
<img src="experiments/5.full_transformer_encoder/attention_matrix.png" width="700">
</p>

**3. Intermediate representations**

The representation of a selected nucleotide is examined at different stages of the encoder. Its original embedding is compared with its final representation after positional information, attention, residual connections, LayerNorm and the feed-forward network have been applied.

<p align="center">
<img src="experiments/5.full_transformer_encoder/representation_before_after.png" width="800">
</p>

Together, these analyses provide insight into how the Transformer represents individual nucleotides and processes sequence-level context through its encoder.

<br>

## Important limitation
The model was trained on a synthetic DNA dataset, so the observed attention patterns should not be interpreted as confirmed biological mechanisms. The interpretation work demonstrates how to investigate learned sequence representations and provides a foundation for testing whether similar patterns are recovered from real biological data.

## Acknowledgements
ChatGPT (OpenAI) was used as a learning and reference tool. The workflow diagram in README was generated with ChatGPT.
