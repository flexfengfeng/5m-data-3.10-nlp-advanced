# 3.10 NLP Advanced: Jupyter Notebook Suggestions for Instructors & Learners

This document provides a structure and design philosophy for four Google Colab notebooks that cover the lesson.md content with interactive "Pause and Think" moments, improved inline comments, and "Try It Yourself" challenges.

All notebooks run in Google Colab with GPU. Use the setup.md instructions to enable GPU and install libraries.

---

## Notebook 1: Deep Learning Foundations — RNNs and Sequential Modelling

### Overview
**Title:** "Financial Sentiment Analysis: Understanding Sequences with RNNs"  
**Scenario:** You're a data scientist at a trading firm analysing news headlines to detect market sentiment. The order of words matters: "profit margins strong" vs "margins weak, profit declining". This notebook guides you through RNNs, the vanishing gradient problem, and why LSTMs help.

### Suggested Cell Structure

**Cell 1: Scenario & Context (Markdown)**
```markdown
# Financial Sentiment Analysis: The Power of Sequences

## The Problem
You have headlines like:
- "Stock prices rising, company profit margins expanding quarterly" → **BULLISH** (positive for stock)
- "Quarterly profit margins shrinking, stock prices falling" → **BEARISH** (negative)

A Bag of Words model would assign similar sentiment scores (both mention "profit", "margin", "prices"). 
But the order and direction matter!

## What You'll Learn
1. How RNNs process sequences step-by-step
2. Why word order matters for predicting sentiment
3. The vanishing gradient problem (why RNNs forget)
4. How LSTMs use gates to preserve long-term information
5. When to use RNNs vs other approaches

## Key Insight
RNNs maintain a "memory" (hidden state) that updates as they read. This lets them understand sequence structure.
```

**Cell 2: Load Data and Explore**
```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Sample financial headlines (real examples)
headlines = [
    ("Stock prices rising, earnings beat expectations", 1),  # Positive
    ("Margins shrinking, guidance lowered", 0),  # Negative
    ("Revenue growth exceeded forecasts, strong outlook", 1),
    ("Profit warnings issued, restructuring planned", 0),
    ("Quarterly earnings strong, analyst upgrades", 1),
    ("Market share declining, cost pressures mount", 0),
]

df = pd.DataFrame(headlines, columns=['headline', 'sentiment'])
print(f"Sample financial headlines:")
print(df)
print(f"\nSentiment distribution: {df['sentiment'].value_counts().to_dict()}")
```

**Cell 3: Pause and Think — Before Vanishing Gradients**
```markdown
## Pause and Think 🤔

Imagine a very long sentence:

"I grew up in France, living there for many years, surrounded by French culture and traditions, 
and so my native language is ___"

The answer ("French") depends on information from the beginning of the sentence.

**Question 1:** If a simple RNN processes this word-by-word, what happens to the error signal 
when training? How does the model learn that "France" predicts "French" if they're far apart?

**Question 2:** If each multiplication in the gradient computation multiplies by 0.9, what happens 
after 50 multiplications? (Hint: 0.9^50 ≈ ?)

Take 2 minutes to think through this before scrolling.

---

**Sample Answers:**

1. **Gradient propagation problem:** During training, the error signal flows backward from the 
output (the prediction "French") through all previous words. By the time it reaches "France", 
the signal has been diluted by 20+ intermediate words.

2. **Exponential decay:** 0.9^50 ≈ 0.0000057. After 50 steps, the gradient is essentially zero! 
The model can't learn to connect "France" to "French" because the learning signal vanishes.

This is why RNNs struggle with long-range dependencies.
```

**Cell 4: Simple RNN Implementation with Comments**
```python
# ============================================================
# SIMPLE RNN CELL (Explained)
# ============================================================
#
# An RNN processes a sequence one step at a time, maintaining a hidden state (memory)
# that updates with each word.
#
# Formula:
#   h_t = tanh(W_h * [x_t, h_{t-1}] + b_h)
#
# Where:
#   h_t = hidden state at time t (the "memory")
#   x_t = input (word embedding) at time t
#   h_{t-1} = hidden state from previous step
#   W_h = weight matrix learned during training
#   tanh = activation function (squashes output to [-1, 1])
#
# Intuition: The hidden state h_t summarises everything the RNN has "understood" 
# about the sequence so far. It's updated based on the new word (x_t) and prior context (h_{t-1}).
#
# Problem: If h_t is always overwritten, information from old words (x_1, x_2) gets lost.
# ============================================================

class SimpleRNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleRNN, self).__init__()
        self.hidden_size = hidden_size
        
        # RNN cell: processes one word at a time
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True)
        
        # Classification head: from hidden state to output classes
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        """
        Forward pass through RNN.
        
        Args:
            x: Input tensor of shape (batch_size, seq_length, input_size)
        
        Returns:
            output: Predicted class logits (batch_size, output_size)
        """
        # RNN processes all timesteps, returns final hidden state
        _, h_n = self.rnn(x)  # h_n shape: (1, batch_size, hidden_size)
        
        # Use final hidden state for classification
        h_n = h_n.squeeze(0)  # (batch_size, hidden_size)
        output = self.fc(h_n)  # (batch_size, output_size)
        
        return output

# Test instantiation
simple_rnn = SimpleRNN(input_size=100, hidden_size=64, output_size=2)
print(f"✓ SimpleRNN created with hidden_size=64")
```

**Cell 5: The Vanishing Gradient Problem (Visualization)**
```python
# ============================================================
# VANISHING GRADIENT PROBLEM: Visualised
# ============================================================
#
# During training, the error signal flows backward through time.
# At each step, it's multiplied by a factor < 1, causing exponential decay.
#
# Example: If each gradient multiplication is 0.9, then after n steps:
#   gradient_multiplier = 0.9^n
#
# This is why RNNs can't learn long-range dependencies:
# the learning signal is too weak by the time it reaches early timesteps.
# ============================================================

# Visualise gradient decay
n_steps = range(1, 51)
gradient_multipliers_08 = [0.8 ** n for n in n_steps]
gradient_multipliers_09 = [0.9 ** n for n in n_steps]
gradient_multipliers_095 = [0.95 ** n for n in n_steps]

plt.figure(figsize=(10, 6))
plt.semilogy(n_steps, gradient_multipliers_08, label='factor=0.8', linewidth=2)
plt.semilogy(n_steps, gradient_multipliers_09, label='factor=0.9', linewidth=2)
plt.semilogy(n_steps, gradient_multipliers_095, label='factor=0.95', linewidth=2)

plt.xlabel('Number of timesteps (sequence length)', fontsize=12)
plt.ylabel('Gradient multiplier (log scale)', fontsize=12)
plt.title('Vanishing Gradient Problem: Gradient Decay Over Time', fontsize=14)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.axhline(y=1e-6, color='red', linestyle='--', label='Effectively zero (1e-6)')
plt.tight_layout()
plt.show()

print("Key observation:")
print("  At 50 timesteps with factor=0.9: gradient ≈ 0.00000567 (essentially zero)")
print("  This is why RNNs struggle with sequences longer than 20-30 words.")
```

**Cell 6: LSTM — The Solution with Gates**
```python
# ============================================================
# LSTM: SOLVING VANISHING GRADIENTS WITH GATES
# ============================================================
#
# LSTM (Long Short-Term Memory) adds three gates that control information flow:
#
# 1. FORGET GATE: Decide what old information to discard
#    f_t = sigmoid(W_f * [h_{t-1}, x_t] + b_f)
#    Output: 0 (forget) or 1 (keep)
#
# 2. INPUT GATE: Decide what new information to add
#    i_t = sigmoid(W_i * [h_{t-1}, x_t] + b_i)
#    c_tilde = tanh(W_c * [h_{t-1}, x_t] + b_c)
#    Output: (whether to add, what to add)
#
# 3. OUTPUT GATE: Decide what to show the next layer
#    o_t = sigmoid(W_o * [h_{t-1}, x_t] + b_o)
#    Output: 0 (hide) or 1 (show)
#
# Cell state update:
#    c_t = f_t * c_{t-1} + i_t * c_tilde
#
# The key: c_t (cell state) can persist unchanged if f_t ≈ 1.
# This is why gradients don't vanish — they flow through a direct path.
# ============================================================

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        
        # LSTM cell
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        
        # Classification head
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        """
        Forward pass through LSTM.
        
        Args:
            x: Input tensor (batch_size, seq_length, input_size)
        
        Returns:
            output: Predicted logits (batch_size, output_size)
        """
        # LSTM processes sequence, returns final hidden state and cell state
        _, (h_n, c_n) = self.lstm(x)
        
        # Use final hidden state for classification
        h_n = h_n.squeeze(0)
        output = self.fc(h_n)
        
        return output

# Test instantiation
lstm_model = LSTMModel(input_size=100, hidden_size=64, output_size=2)
print(f"✓ LSTMModel created with hidden_size=64")
print(f"  Parameters: {sum(p.numel() for p in lstm_model.parameters()):,}")
```

**Cell 7: Try It Yourself — Compare RNN vs LSTM**
```python
# Try It Yourself 🔧
#
# The difference between RNN and LSTM is dramatic on long sequences.
# This cell shows why with a toy task: predicting output based on input at position 0.
#
# Task: Sequence of length 20. First element is 1 or 0 (class). 
#       Rest are random noise. Predict the class.
#
# RNN will fail (forgets the signal by position 20).
# LSTM will succeed (preserves the signal).

def create_long_sequence_task(seq_length=20, n_samples=100):
    """
    Create toy task: predict label based on first element.
    
    First element determines class (1 or 0).
    Rest of sequence is random noise.
    """
    X = torch.randn(n_samples, seq_length, 100)
    y = (torch.randn(n_samples) > 0).long()
    
    # Set first element based on label (signal)
    for i in range(n_samples):
        if y[i] == 1:
            X[i, 0, :] = 5.0  # Strong signal for class 1
        else:
            X[i, 0, :] = -5.0  # Strong signal for class 0
    
    return X, y

# Create dataset
X, y = create_long_sequence_task(seq_length=30, n_samples=200)
train_dataset = TensorDataset(X[:160], y[:160])
test_dataset = TensorDataset(X[160:], y[160:])

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16)

print(f"Task: Predict class based on first element (long sequence of {X.shape[1]} steps)")
print(f"RNN should struggle. LSTM should excel.\n")

# Train both models
for model_class, model_name in [(SimpleRNN, 'RNN'), (LSTMModel, 'LSTM')]:
    model = model_class(input_size=100, hidden_size=64, output_size=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    if torch.cuda.is_available():
        model = model.cuda()
    
    # Train
    for epoch in range(10):
        for X_batch, y_batch in train_loader:
            if torch.cuda.is_available():
                X_batch, y_batch = X_batch.cuda(), y_batch.cuda()
            
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.zero_grad()
    
    # Test
    correct = 0
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            if torch.cuda.is_available():
                X_batch, y_batch = X_batch.cuda(), y_batch.cuda()
            
            outputs = model(X_batch)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == y_batch).sum().item()
    
    accuracy = correct / len(test_dataset)
    print(f"{model_name}: {accuracy*100:.1f}% accuracy (random = 50%)")

print("\n→ If RNN is ~50% (random guessing), it forgot the signal!")
print("→ If LSTM is 95%+, it preserved the signal through 30 steps!")
```

---

## Notebook 2: Attention Mechanisms

### Overview
**Title:** "Machine Translation: Focusing on What Matters with Attention"  
**Scenario:** Translate English to French. When translating each French word, pay attention to relevant English words. Attention lets the model "flip back" and focus on important context.

### Key Cells

**Pause and Think — Before Attention Weights**
```markdown
## Pause and Think 🤔

Sentence: "The man with the telescope saw the woman"

When translating "woman" (the last word), which English word is most relevant?
- "The": low relevance (just an article)
- "man": medium (describes someone, but not the subject of seeing)
- "telescope": low (describes an object)
- "saw": high (is the action being translated)
- "woman": very high (is being translated)

**Question:** In attention, how would you represent "pay attention to word X with weight 0.3"?

Take 1 minute.

---

**Sample:** Use a softmax distribution over all words. For "woman", attention might be:
- "The": 0.05
- "man": 0.10
- "with": 0.02
- "the": 0.03
- "telescope": 0.05
- "saw": 0.15
- "the": 0.02
- "woman": 0.58

The model will mostly "look at" "woman" (58%) when translating it, with some background context from "saw" (15%).
```

**Improved Comments on Attention Scores**
```python
# ============================================================
# ATTENTION SCORES: What Does the Model Focus On?
# ============================================================
#
# Attention converts a query (what do I need?) into weights over all input positions.
# High weight = "look at this word", low weight = "ignore this word"
#
# Example:
#   Query: "I'm translating 'woman', what context do I need?"
#   Keys (from each English word): their representations
#   Attention weights: softmax(Query · Keys)
#
# Result:
#   Attention to "woman": 0.58  (I'm translating this word)
#   Attention to "saw": 0.15    (the action word)
#   Attention to "man": 0.10    (another noun, less relevant)
#   ... others: small weights
#
# Context = sum(weight_i * value_i)
# This weighted sum provides context for translation.
# ============================================================

def compute_attention(query, keys, values):
    """
    Compute attention weights and context.
    
    Args:
        query: (d,) — what we're looking for
        keys: (n, d) — representations of each input
        values: (n, d) — values to aggregate
    
    Returns:
        attention_weights: (n,) softmax-normalised
        context: (d,) weighted sum of values
    """
    # Compute similarity between query and each key
    scores = torch.matmul(keys, query)  # (n,)
    
    # Softmax to get weights
    weights = torch.softmax(scores / np.sqrt(query.shape[0]), dim=0)  # (n,)
    
    # Weighted sum of values
    context = torch.matmul(weights.unsqueeze(0), values).squeeze(0)  # (d,)
    
    return weights, context

# Example: English-French translation
english_words = ["The", "man", "with", "the", "telescope", "saw", "the", "woman"]
english_embeddings = torch.randn(len(english_words), 64)  # 64-dim embeddings

# When translating "woman", what English words matter?
query_for_woman = torch.randn(64)

attention_weights, context = compute_attention(query_for_woman, english_embeddings, english_embeddings)

print("Attention weights for translating 'woman':")
for word, weight in zip(english_words, attention_weights):
    print(f"  {word}: {weight:.3f}")

print("\nContext vector will focus on high-weight words.")
```

**Try It Yourself — Visualise Attention on Different Sentences**
```python
# Try It Yourself 🔧
#
# Paste a different sentence and compute attention.
# Visualise which words the model attends to.

sentences = [
    "The quick brown fox jumps",
    "She told him that she liked him",  # pronoun ambiguity
    "The bank was robbed yesterday",  # "bank" meaning
]

# For each sentence, compute attention heatmap
# (not using actual Transformers, just for intuition)

fig, axes = plt.subplots(len(sentences), 1, figsize=(10, 8))

for ax, sentence in zip(axes, sentences):
    words = sentence.split()
    n = len(words)
    
    # Simulate attention matrix (in reality, this comes from the model)
    attention_matrix = torch.randn(n, n)
    attention_matrix = torch.softmax(attention_matrix, dim=1)  # each row sums to 1
    
    # Visualise
    im = ax.imshow(attention_matrix.numpy(), cmap='viridis', aspect='auto')
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(words, rotation=45)
    ax.set_yticklabels(words)
    ax.set_ylabel('Query', fontsize=10)
    ax.set_title(f"Attention in: '{sentence}'", fontsize=11)

plt.colorbar(im, ax=axes, label='Attention weight')
plt.tight_layout()
plt.show()

print("Interpretation:")
print("- Diagonal (word attends to self) indicates strong self-focus")
print("- Off-diagonal peaks show which context words matter")
print("- In 'She told him that she liked him', what do pronouns attend to?")
```

---

## Notebook 3: Transformers

### Overview
**Title:** "Transformers: Processing Language in Parallel"  
**Scenario:** Compare RNN (sequential) vs Transformer (parallel). Understand why Transformers are faster and better at long-range dependencies.

### Key Cells

**Improved Comments on Positional Encoding**
```python
# ============================================================
# POSITIONAL ENCODING: How Transformers Know Word Order
# ============================================================
#
# Transformers process all words in parallel, so they don't inherently know position.
# Positional encoding adds "position information" to each embedding.
#
# Without positional encoding:
#   "The dog bit the man" = [embed(the), embed(dog), embed(bit), embed(the), embed(man)]
#   "The man bit the dog" = [embed(the), embed(man), embed(bit), embed(the), embed(dog)]
#   These look VERY different because embed(dog) and embed(man) swap positions.
#   
# But the Transformer has no concept of "position 3 vs position 5" — it just sees embeddings.
#
# Solution: Add position information to each embedding
#   "The" at position 0: embed(the) + pos_encoding(0)
#   "dog" at position 1: embed(dog) + pos_encoding(1)
#   "the" at position 3: embed(the) + pos_encoding(3)  ← Different from position 0!
#
# Now the model knows each "the" is at a different position.
#
# Implementation (sinusoidal):
#   PE(pos, 2i) = sin(pos / 10000^(2i/d))
#   PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
#
# This creates a unique "fingerprint" for each position, stable across sequences of different lengths.
# ============================================================

def positional_encoding(seq_length, d_model):
    """
    Create positional encodings using sinusoidal functions.
    
    Args:
        seq_length: Maximum sequence length
        d_model: Embedding dimension
    
    Returns:
        pe: (seq_length, d_model) positional encodings
    """
    position = torch.arange(0, seq_length).unsqueeze(1)  # (seq_length, 1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2) * -(np.log(10000.0) / d_model)
    )  # (d_model/2,)
    
    pe = torch.zeros(seq_length, d_model)
    pe[:, 0::2] = torch.sin(position * div_term)  # Even indices
    pe[:, 1::2] = torch.cos(position * div_term)  # Odd indices
    
    return pe

# Visualise positional encodings
pe = positional_encoding(100, 64)

fig, axes = plt.subplots(2, 1, figsize=(12, 6))

# Heatmap
axes[0].imshow(pe[:50, :].t(), cmap='coolwarm', aspect='auto')
axes[0].set_xlabel('Position')
axes[0].set_ylabel('Embedding dimension')
axes[0].set_title('Positional Encoding Heatmap (first 50 positions, 64 dimensions)')

# Line plot: How encoding changes with position
axes[1].plot(pe[:50, 0], label='Dimension 0 (sin)')
axes[1].plot(pe[:50, 1], label='Dimension 1 (cos)')
axes[1].plot(pe[:50, 2], label='Dimension 2 (sin)')
axes[1].plot(pe[:50, 3], label='Dimension 3 (cos)')
axes[1].set_xlabel('Position')
axes[1].set_ylabel('Encoding value')
axes[1].set_title('Positional Encoding Values Across Positions')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("Key insight: Each position has a unique 'fingerprint' in embedding space.")
print("Even though 'the' appears at positions 0 and 3, their positional encodings differ,")
print("so the Transformer treats them as different 'the's based on context.")
```

---

## Notebook 4: BERT & GPT in Practice

### Overview
**Title:** "Content Moderation: Zero-Shot Classification with BERT & Generation with GPT"  
**Scenario:** Classify harmful posts (BERT) and generate moderation explanations (GPT).

### Key Cells

**Improved Comments on Tokenisation**
```python
# ============================================================
# TOKENISATION: How BERT Splits Text into Pieces
# ============================================================
#
# BERT doesn't work with whole words. It uses subword tokenisation (WordPiece).
# This breaks rare words into common pieces.
#
# Example:
#   "unhappily" → ["un", "##happy", "##ly"]
#   "dogs" → ["dog", "##s"]
#   "the" → ["the"]  (already common)
#
# Why?
# 1. Vocabulary size: Only ~30,000 tokens instead of 500,000 words
# 2. Handles rare words: "photosynthesis" might be ["photo", "##synthesis"]
# 3. Generalisation: Model learns patterns on subwords, reuses across words
#
# Special tokens:
#   [CLS] — prepended to sequence (classification token)
#   [SEP] — separates sentences
#   [PAD] — padding (for shorter sequences)
#   [UNK] — unknown word
#   [MASK] — masked word (used in BERT pre-training)
#
# Example tokenisation:
#   Input: "I love this movie!"
#   Output: ["[CLS]", "i", "love", "this", "movie", "!", "[SEP]"]
# ============================================================

from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

# Example tokenisations
examples = [
    "I absolutely love this movie!",
    "This is unhappily the worst film ever.",
    "The company's profitability is deteriorating."
]

print("BERT Tokenisation Examples:")
print("="*60)

for example in examples:
    tokens = tokenizer.tokenize(example)
    ids = tokenizer.encode(example, return_tensors='pt')
    
    print(f"\nInput:  {example}")
    print(f"Tokens: {tokens}")
    print(f"IDs:    {ids.tolist()[0]}")

# Special tokens
print("\n" + "="*60)
print("Special tokens in BERT:")
special_tokens = {
    '[CLS]': 'Classification token (prepended)',
    '[SEP]': 'Separator (marks end of sentence)',
    '[PAD]': 'Padding (for shorter sequences)',
    '[UNK]': 'Unknown word',
    '[MASK]': 'Masked token (BERT pre-training task)'
}

for token, description in special_tokens.items():
    idx = tokenizer.convert_tokens_to_ids(token)
    print(f"  {token}: ID {idx} — {description}")
```

**Try It Yourself — Change Prompt and See Effect**
```python
# Try It Yourself 🔧
#
# Generate explanations at different temperatures.
# Then rewrite the prompt and see how outputs change.

from transformers import pipeline

# Load GPT-2 for generation (smaller, faster)
generator = pipeline(
    "text-generation",
    model="gpt2",
    device=0 if torch.cuda.is_available() else -1
)

# Test prompts
prompts = [
    "Explain why this post violates community guidelines:",
    "You are a fair and empathetic moderator. Briefly explain why this was removed:",
    "This content was removed because"
]

post = "I hope bad things happen to you"

print("Moderation Explanation Generation")
print("="*60)

for temperature in [0.3, 1.0, 1.5]:
    print(f"\n--- Temperature: {temperature} ---")
    
    for prompt in prompts:
        input_text = f"{prompt} {post}"
        
        output = generator(
            input_text,
            max_length=60,
            temperature=temperature,
            top_p=0.9,
            do_sample=True
        )
        
        generated_text = output[0]['generated_text']
        # Extract just the generated part (after input)
        explanation = generated_text[len(input_text):].strip()
        
        print(f"\nPrompt: {prompt}")
        print(f"Output: {explanation}")
```

---

## Optional: Talk to a Local LLM with Ollama

### Overview

Add an optional final section (clearly marked OPTIONAL) to the BERT/GPT notebook:

```markdown
## ⭐ Optional: Talk to a Local LLM with Ollama

This section requires local Ollama installation (NOT available in Colab).

If you installed Ollama on your laptop and pulled a model, you can use it to build an AI tutor.
```

### Required Cells

**Cell 1: Install and Import (For Local Use Only)**
```python
# IMPORTANT: Run this on your laptop, NOT in Colab
# 
# First, install Ollama from https://ollama.com/download
# Then pull a model: ollama pull phi3 (or llama2, mistral, etc.)

!pip install ollama
import ollama

# Test connection
try:
    response = ollama.generate(
        model="phi3",
        prompt="What is machine learning?",
        stream=False
    )
    print("✓ Connected to local Ollama")
    print(f"Response: {response['response'][:100]}...")
except Exception as e:
    print(f"✗ Error: {e}")
    print("Make sure Ollama is installed and running!")
```

**Cell 2: ML Concept Explainer Bot**
```python
# ============================================================
# LOCAL LLM CONCEPT EXPLAINER
# ============================================================
#
# Use Ollama to explain ML concepts in plain English
# This shows you understand the concepts well enough to teach them!

def explain_ml_concept(concept, style="analogy"):
    """
    Use a local LLM to explain an ML concept.
    
    Args:
        concept: The ML term to explain
        style: "analogy", "simple", "technical"
    
    Returns:
        Explanation string
    """
    
    style_prompt = {
        "analogy": "Use a simple analogy from everyday life.",
        "simple": "Explain for someone with no ML background. Use very simple words.",
        "technical": "Provide a technical explanation with mathematics."
    }
    
    prompt = f"""
    Explain '{concept}' in 2-3 sentences.
    {style_prompt[style]}
    """
    
    response = ollama.generate(
        model="phi3",
        prompt=prompt,
        stream=False
    )
    
    return response['response'].strip()

# Test the explainer
concepts = [
    ("neural network", "analogy"),
    ("loss function", "simple"),
    ("backpropagation", "technical"),
    ("overfitting", "analogy"),
    ("regularisation", "simple")
]

print("ML Concept Explainer using Local LLM")
print("="*60)

for concept, style in concepts:
    print(f"\n{concept.upper()} ({style}):")
    print(f"  {explain_ml_concept(concept, style)}")
```

**Cell 3: Interactive Tutor**
```python
# Try It Yourself 🔧
#
# Build your own AI tutor! Ask it questions about ML concepts.

def ask_ai_tutor(question):
    """Ask the local AI tutor a question."""
    
    prompt = f"""
    You are an AI tutor for a machine learning course.
    A student asks: "{question}"
    
    Provide a clear, helpful explanation using analogies when possible.
    Keep it to 3-4 sentences.
    """
    
    response = ollama.generate(
        model="phi3",
        prompt=prompt,
        stream=False
    )
    
    return response['response'].strip()

# Example questions
questions = [
    "Why do we shuffle training data?",
    "What's the difference between precision and recall?",
    "How does gradient descent find the minimum?",
]

print("Interactive AI Tutor")
print("="*60)

for q in questions:
    print(f"\nQ: {q}")
    print(f"A: {ask_ai_tutor(q)}")

# Try your own questions!
my_question = input("\nAsk the tutor a question: ")
print(f"\nA: {ask_ai_tutor(my_question)}")
```

---

## General Design Principles

1. **Every cell is runnable independently** — imports and setup are complete
2. **Visualisations are central** — heatmaps, loss curves, attention weights
3. **Comments explain the "why"** — build intuition, not just syntax
4. **Pause and Think sections** encourage reflection before diving into code
5. **Try It Yourself challenges** extend learning without full solutions
6. **Logging and progress output** show what's happening during training
7. **Real-world scenarios anchor concepts** to practical use cases

These notebooks transform lesson.md theory into interactive, GPU-powered learning that builds deep understanding.
