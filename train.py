# ============================================================
# MINI GENERATIVE AI MODEL
# Character-Level Text Generator using LSTM
# ============================================================

# -----------------------------
# SAMPLE TRAINING DATASET
# -----------------------------
# This is the text our model will learn from.
# The model tries to learn patterns between characters.

text = """
artificial intelligence is powerful
deep learning learns patterns
machine learning is interesting
neural networks can generate text
generative ai creates content
"""


# ============================================================
# TOKENIZATION
# ============================================================

# Extract all unique characters from the dataset
# Example:
# ['a', 'b', 'c', ...]

chars = sorted(list(set(text)))

# Total number of unique characters
vocab_size = len(chars)

# Create character -> integer mapping
# Example:
# 'a' -> 0
# 'b' -> 1

char_to_idx = {
    ch: i for i, ch in enumerate(chars)
}

# Create integer -> character mapping
# Example:
# 0 -> 'a'
# 1 -> 'b'

idx_to_char = {
    i: ch for i, ch in enumerate(chars)
}

# Print vocabulary mapping
print("Character to Index Mapping:")
print(char_to_idx)


# ============================================================
# ENCODE TEXT INTO NUMBERS
# ============================================================

# Convert every character in the text
# into its corresponding integer index

encoded_text = [
    char_to_idx[ch]
    for ch in text
]

print("\nEncoded Text Sample:")
print(encoded_text[:50])


# ============================================================
# CREATE TRAINING SEQUENCES
# ============================================================

# Sequence length means:
# how many previous characters the model sees
# before predicting the next one

sequence_length = 10

# Input sequences
X = []

# Target characters
Y = []

# Example:
#
# Input  : "artificia"
# Target : "l"
#
# Model learns:
# given previous characters,
# predict the next character.

for i in range(len(encoded_text) - sequence_length):

    # Input sequence
    input_seq = encoded_text[i:i + sequence_length]

    # Next character after sequence
    target = encoded_text[i + sequence_length]

    X.append(input_seq)
    Y.append(target)

print("\nFirst Training Example:")
print("Input Sequence :", X[0])
print("Target Character Index :", Y[0])


# ============================================================
# CONVERT DATA INTO TENSORS
# ============================================================

# PyTorch works with tensors instead of Python lists

import torch

X = torch.tensor(X)
Y = torch.tensor(Y)

print("\nTensor Shapes:")
print("X Shape:", X.shape)
print("Y Shape:", Y.shape)


# ============================================================
# BUILD THE NEURAL NETWORK
# ============================================================

import torch.nn as nn


class TextGenerator(nn.Module):

    def __init__(self, vocab_size):

        super().__init__()

        # ------------------------------------------------
        # EMBEDDING LAYER
        # ------------------------------------------------
        # Converts character indices into dense vectors
        #
        # Example:
        # 'a' -> [0.12, -0.45, 0.88, ...]
        #
        # This helps the model learn relationships
        # between characters.

        self.embedding = nn.Embedding(
            vocab_size,
            32
        )

        # ------------------------------------------------
        # LSTM LAYER
        # ------------------------------------------------
        # Learns sequential patterns in text.
        #
        # Input Size  = 32
        # Hidden Size = 128

        self.lstm = nn.LSTM(
            input_size=32,
            hidden_size=128,
            batch_first=True
        )

        # ------------------------------------------------
        # FULLY CONNECTED LAYER
        # ------------------------------------------------
        # Converts LSTM output into probabilities
        # for the next character.

        self.fc = nn.Linear(
            128,
            vocab_size
        )

    # ====================================================
    # FORWARD PASS
    # ====================================================

    def forward(self, x):

        # Convert indices to embeddings
        x = self.embedding(x)

        # Pass through LSTM
        output, _ = self.lstm(x)

        # Take only the last output
        output = output[:, -1, :]

        # Pass through final layer
        output = self.fc(output)

        return output


# ============================================================
# INITIALIZE MODEL
# ============================================================

model = TextGenerator(vocab_size)

# CrossEntropyLoss is commonly used
# for classification problems

loss_function = nn.CrossEntropyLoss()

# Adam optimizer updates model weights
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)


# ============================================================
# TRAINING LOOP
# ============================================================

epochs = 300

print("\nTraining Started...\n")

for epoch in range(epochs):

    # Forward pass
    outputs = model(X)

    # Calculate prediction error
    loss = loss_function(outputs, Y)

    # Clear previous gradients
    optimizer.zero_grad()

    # Backpropagation
    loss.backward()

    # Update weights
    optimizer.step()

    # Print progress every 20 epochs
    if epoch % 20 == 0:

        print(
            f"Epoch {epoch}, Loss: {loss.item()}"
        )


# ============================================================
# TEXT GENERATION FUNCTION
# ============================================================

def generate_text(start_text, length=100):

    # Set model to evaluation mode
    model.eval()

    # Initial generated text
    generated = start_text

    # Convert starting text into indices
    input_seq = [
        char_to_idx[ch]
        for ch in start_text
    ]

    # Generate characters one by one
    for _ in range(length):

        # Take last sequence_length characters
        x = torch.tensor(
            [input_seq[-sequence_length:]]
        )

        # Disable gradient calculation
        with torch.no_grad():

            prediction = model(x)

        # Pick character with highest probability
        predicted_char_idx = torch.argmax(
            prediction
        ).item()

        # Convert index back to character
        predicted_char = idx_to_char[
            predicted_char_idx
        ]

        # Add predicted character to output
        generated += predicted_char

        # Add prediction to sequence
        input_seq.append(
            predicted_char_idx
        )

    return generated


# ============================================================
# GENERATE TEXT
# ============================================================

print("\nGenerated Text:\n")

print(
    generate_text("love")
)