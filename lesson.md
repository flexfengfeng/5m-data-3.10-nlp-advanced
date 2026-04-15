# 3.10 NLP Advanced: Deep Learning for Natural Language — From RNNs to BERT & GPT

## Why This Matters: Two Ways of Reading

When you read a sentence like "I grew up in France, so my native language is ___", how do you understand it?

**Your brain (bidirectional):** You read the whole sentence at once. "France" is relevant because you know the sentence is about language. You use context from all directions.

**Traditional left-to-right (like GPT):** You read word by word, left to right: "I grew up in France, so my native language is...". You don't know what's coming next, so you predict based only on what you've seen.

This lesson explains the difference:

- **BERT** (Bidirectional Encoder Representations from Transformers): Reads the whole sentence at once, like you do. Best for understanding tasks (classification, finding answers in text, recognising entities)
- **GPT** (Generative Pre-trained Transformer): Reads left to right, predicting one word at a time. Best for generation tasks (writing, summarisation, dialogue)

Classical NLP (lesson 3.9) used hand-crafted features (TF-IDF, n-grams). Deep learning automatically learns features, capturing meaning and long-range dependencies that classical methods miss.

---

## Course Overview: Four Parts in 3 Hours

This lesson covers:
- **Part 1** (40 min): Deep Learning for NLP — RNNs, LSTM, GRU, vanishing gradients
- **Part 2** (30 min): Attention Mechanisms — looking back at all previous context
- **Part 3** (20 min): Transformers — the architecture that replaced RNNs
- **Part 4** (50 min): BERT & GPT in Practice — fine-tuning for real tasks, using Hugging Face

---

# PART 1: DEEP LEARNING FOR NLP (40 min)

## The Shift from Classical to Deep Learning

**Classical NLP (lesson 3.9):**
- Hand-crafted features: TF-IDF, n-grams, topic models
- Features are fixed before training
- Models are simple (logistic regression, SVM)

**Deep Learning NLP:**
- Automatic feature extraction through neural networks
- Features are learned during training
- Models are complex (RNNs, Transformers)

**Why the shift?**

Classical features like TF-IDF capture "what words are in the text" but not "what the text means". Two sentences with different word orders but same words might have completely opposite meanings:

```
"The ball hit the window and it broke."
"The window hit the ball and it broke."
```

TF-IDF treats these identically (same words, same counts). A human (and a deep learning model) knows they're different.

---

## Recurrent Neural Networks (RNNs): Processing Sequences

An **RNN** processes text word by word, maintaining a "memory" (hidden state) that updates as it reads.

### Intuition: Reading a Book

Imagine reading a mystery novel word by word. After each word, you update your understanding:

```
Read: "The detective entered..."
Memory: "Someone is investigating"

Read: "...the dark mansion."
Memory: "Someone is investigating a scary place"

Read: "She saw a body."
Memory: "A murder has occurred. The detective will solve it."
```

Each word updates your understanding (hidden state). You don't need to remember every word verbatim — you remember the essence.

### RNN Math (Simplified)

```
hidden_state_t = activation(W * [input_t, hidden_state_{t-1}] + b)
output_t = softmax(U * hidden_state_t)
```

At each timestep t:
1. Combine current input with previous hidden state
2. Apply weights and activation
3. Generate output (next word prediction, sentiment, etc.)

### The Vanishing Gradient Problem

RNNs have a critical flaw: they struggle with long-term dependencies.

**Example:** Predict the next word:
```
"I grew up in France... (many words later) ...my native language is ___"
```

The relevant information ("France") is buried 20+ words back. During training, the gradient (learning signal) propagates backward through all 20 timesteps, getting weaker and weaker. By the time it reaches the early words, it's nearly zero — the model can't learn to use them.

**Mathematically:** Gradients are multiplied at each step. If each multiplication is < 1, the product becomes exponentially small: 0.9^20 ≈ 0.12, 0.5^20 ≈ 10^-6 (effectively zero).

This is why RNNs "forget" long-range dependencies.

---

## LSTM and GRU: Gating Mechanisms

**LSTM (Long Short-Term Memory)** and **GRU (Gated Recurrent Unit)** solve vanishing gradients by adding "gates" — mechanisms to selectively remember and forget information.

### LSTM: Three Gates

Think of LSTM as a conveyor belt with gates controlling what passes through:

**1. Forget Gate:** Decide which old information to discard
```
forget_gate = sigmoid(W_f * [input_t, hidden_state_{t-1}] + b_f)
# Output: 0 (forget) or 1 (keep)
```

**2. Input Gate:** Decide which new information to add
```
input_gate = sigmoid(W_i * [input_t, hidden_state_{t-1}] + b_i)
new_info = tanh(W_c * [input_t, hidden_state_{t-1}] + b_c)
# Gates: 0 (ignore) or 1 (add)
```

**3. Output Gate:** Decide what to output
```
output_gate = sigmoid(W_o * [input_t, hidden_state_{t-1}] + b_o)
# Gates: 0 (hide) or 1 (show)
```

### Analogy: A Library

- **Forget Gate** = Librarian deciding which old books to archive (forget) vs keep (remember)
- **Input Gate** = Deciding whether a new book is worth adding to the collection
- **Output Gate** = Deciding which books to display to the reader now

The LSTM learns to keep important information (like "France" for predicting language) on the conveyor belt and discard noise.

### GRU: Simpler but Effective

GRU is a lighter version with only two gates (reset and update). It's faster than LSTM but nearly as effective.

---

## Why Gradients Stay Strong

With gates, the error signal can flow through unchanged:

```
Cell state at t = forget_gate * cell_state_{t-1} + input_gate * new_info
Gradient flow = forget_gate (either close to 0 or 1, not multiplied many times)
```

If forget_gate = 1 (keep), the gradient flows directly from future timesteps without vanishing. This solves the fundamental problem of RNNs.

---

## Quick Check Questions — Part 1

**Question 1.1**: An RNN reads: "The quick brown fox jumps over the lazy dog." At each word, it updates its hidden state. What information might the hidden state capture after reading "jumps"?

**Sample Answer:**
The hidden state captures something like: "We're describing the action of a fox. It's moving. It's jumping over something." Importantly, it doesn't need to remember every word verbatim — just the essential meaning. The specific words "quick", "brown" might fade, but "fox is jumping" persists.

**Question 1.2**: Why does the vanishing gradient problem happen more in RNNs than feedforward networks?

**Sample Answer:**
In RNNs, gradients flow backward through time, multiplying at each timestep. If you have a 50-word sentence, the gradient gets multiplied 50 times. If each multiplication is 0.9 (typical), you get 0.9^50 ≈ 0.0000057. The gradient nearly vanishes. In feedforward networks, the same weight is used once per layer, not repeated, so the problem is less severe.

**Question 1.3**: A movie is 2 hours (7200 seconds). An RNN processes words at 3 words/second. How many timesteps is that? Would an LSTM help?

**Sample Answer:**
7200 seconds * 3 words/sec = 21,600 words. That's 21,600 RNN steps, way beyond typical RNN capacity. LSTMs help, but even LSTMs struggle with sequences this long (though better than plain RNNs). This is where Transformers (coming in Part 3) help — they can attend to any position without sequential processing.

---

# PART 2: ATTENTION MECHANISMS (30 min)

## The Bottleneck Problem

RNNs (even LSTMs) face a fundamental limitation: all information about the input must fit into a fixed-size hidden state.

**Example:** Translating a long sentence from English to French.

```
English: "The cat, which was very old and lazy, sat on the mat."
French:  "Le chat, qui était très vieux et paresseux, s'assis sur le tapis."
```

The RNN reads all 14 words and produces a hidden state (a fixed-size vector, say 512 dimensions). This vector must compress everything about the sentence. Then the decoder RNN reads this one vector and generates the French translation.

**The problem:** Can a 512-dimensional vector really capture all nuance of a 14-word sentence? Often, no. Important information is lost.

---

## Attention: Looking Back

**Attention** solves this by letting the model look back at ALL previous words when generating each output.

### Intuition: A Translator with Notes

Imagine you're translating a document. Instead of reading the entire English text, compressing it to memory, then translating:

1. Read a sentence
2. When you write each French word, flip back through the English text and look at relevant parts
3. Use those relevant parts to guide your translation

**Attention** is this flipping-back mechanism. At each decoding step, the model asks: "Which input words are relevant to generating this output word?"

### Mechanism: Three Vectors

For each output position, compute:

**1. Query (Q):** "What information do I need right now?"
```
Q = W_q * hidden_state_decoder
```

**2. Key (K) & Value (V):** For each input word, provide a key and value
```
K = W_k * hidden_state_encoder_per_word
V = W_v * hidden_state_encoder_per_word
```

**3. Attention Weights:** Match query to keys
```
attention_weight = softmax(Q · K / sqrt(dim))
```

**4. Context:** Aggregate values based on attention weights
```
context = sum(attention_weight * V)
```

### Example: Translating "book"

When translating "book" from English, the model:

1. Produces a query: "I need to translate a noun"
2. Computes attention weights for each English word
   - "The" (article, low relevance): 0.05
   - "cat" (noun, contextual): 0.15
   - "sat" (verb, less relevant): 0.10
   - "book" (noun, exact match): 0.60
   - "on" (preposition, low): 0.05
   - (others): small weights
3. Context = 0.60 * (embedding of "book") + 0.15 * (embedding of "cat") + ...
4. Use context to generate French translation

The model learned that "book" and other nouns deserve high attention. It paid less attention to "the", "on", "sat".

---

## Self-Attention: Attending Within the Same Sentence

**Self-attention** is when each word attends to all other words in the same sentence (not comparing input to output).

Example: "The bank was robbed yesterday."

When processing "bank", self-attention computes:

```
Attention weights:
- The (article): 0.1
- bank (self): 0.5  (high, it's about itself)
- was (verb): 0.1
- robbed (verb): 0.15
- yesterday (temporal): 0.15
```

The model learns what contextual words matter. "robbed" gets higher weight (it's why the bank matters) than "yesterday" (temporal but less central).

---

## Why Attention Matters for Long-Range Dependencies

RNNs process left-to-right. "France" (word 5) must propagate its signal through 15+ words to influence the language prediction. Attention shortcuts this: the language prediction directly looks back at "France" with high attention weight.

No intermediate words dilute or forget the signal. This is why attention-based models (Transformers) solve the long-range dependency problem that plagued RNNs.

---

## Quick Check Questions — Part 2

**Question 2.1**: In machine translation, a model translates "She saw the cat that was sleeping." When generating the French word for "sleeping", what English word should the model attend to most? Why?

**Sample Answer:**
"sleeping" — it's the direct translation. But also "cat" is important (what's sleeping?). The attention weights might be: sleeping (0.60), cat (0.25), was (0.10), she (0.05). The model should focus on the verb being translated, then the subject.

**Question 2.2**: Self-attention computes attention within a single sentence. If a word's self-attention to itself (diagonal of attention matrix) is always 1.0, is that good or bad?

**Sample Answer:**
It depends. For some tasks, yes — each word should mostly attend to itself plus context. But an attention weight of 1.0 to self means it ignores context completely, which is bad for disambiguating meaning. A balanced value (0.3–0.5 to self, rest to context) is usually better.

---

# PART 3: TRANSFORMERS (20 min)

## The "Attention is All You Need" Revolution (2017)

The 2017 paper "Attention is All You Need" introduced **Transformers**, which removed RNNs entirely and used only attention.

### Key Insight

RNNs process sequences sequentially: word 1, then word 2, then word 3. This is slow and means each word waits for the previous word's computation.

Transformers process all words in parallel. All words compute their keys, queries, and values simultaneously, then attention matches them. No sequential bottleneck.

**Speed impact:**
- RNN: ~2 minutes to process a 512-word document (sequential)
- Transformer: ~0.5 seconds (parallel on GPU)

This 240x speedup enabled training on massive datasets (billions of words), which led to BERT and GPT.

---

## Encoder vs Decoder vs Encoder-Decoder

### Encoder (BERT-style)

**Architecture:** Stack of attention layers, all looking at the full sequence.

**Input:** Raw text (all words at once)
**Output:** Contextualised embeddings for each word

**Use cases:** Classification, NER, question-answering (find the answer in given text)

**Example:** "I love this movie." → BERT produces embeddings for [I, love, this, movie] that capture context.

### Decoder (GPT-style)

**Architecture:** Stack of attention layers, but each word only attends to previous words (left-to-right).

**Why:** Enforce autoregressive generation — predict one word at a time

**Use cases:** Text generation, language modelling, machine translation (with separate encoder)

**Example:** Start with [I], predict next word → [I, love], predict next → [I, love, this], predict next → [I, love, this, movie]

### Encoder-Decoder (T5-style)

**Architecture:** Encoder reads full input, decoder generates output one word at a time, attending to encoder output.

**Use cases:** Machine translation, summarisation, question-answering (generate answers)

**Example:** Encoder reads English "I love this movie", Decoder generates French word by word, attending to encoder.

---

## Why Transformers Won

| Aspect | RNN | Transformer |
|---|---|---|
| **Parallelisation** | Sequential (slow) | Parallel (fast) |
| **Long-range dependencies** | Difficult (vanishing gradients) | Easy (direct attention) |
| **Interpretability** | Hidden state is black box | Attention weights show what model attends to |
| **Scalability** | Limited by memory | Scales to billions of parameters |

Transformers became the dominant architecture for NLP and now for vision and other domains.

---

## Quick Check Questions — Part 3

**Question 3.1**: An encoder (like BERT) processes a full sentence at once, while a decoder (like GPT) processes word-by-word. Why does this matter for the types of tasks they're good at?

**Sample Answer:**
Encoders need the full context to understand each word. BERT reads "The bank was robbed" all at once, so it knows "bank" is a financial institution (not a river) because of "robbed". GPT generates left-to-right: "The", then "bank", without knowing what's coming. But that's fine for generation — you're producing text word by word anyway.

**Question 3.2**: A transformer uses positional encoding to tell each word its position (1st, 2nd, 3rd, etc.). Why is this necessary if RNNs don't need it?

**Sample Answer:**
RNNs inherently encode position through their sequential processing: position 1 is processed first, position 2 second, etc. Transformers process all positions in parallel, so they have no idea of word order without explicit signals. Positional encoding adds position information to embeddings so the model knows "word at position 5" vs "word at position 3". Without it, "dog bites man" and "man bites dog" would be identical.

---

# PART 4: BERT & GPT IN PRACTICE (50 min)

## BERT: Bidirectional Understanding

### Pre-training Task: Masked Language Modelling

BERT is pre-trained on a simple task: predict masked words.

**Example:**

```
Original: "The quick brown fox jumps over the lazy dog."
Masked: "The quick [MASK] fox jumps over the lazy dog."
Task: Predict "brown"
```

Training on billions of words, BERT learns:
- "quick" is often followed by adjectives (brown, red, tall, etc.)
- "brown" fits the context (describes a fox)
- Semantic relationships (brown and red are colors)

After pre-training, BERT is a powerful feature extractor. Every word has a contextual embedding that captures its meaning in context.

### Fine-tuning for Specific Tasks

Pre-trained BERT is generic. To use it for your task, add a task-specific layer on top and fine-tune:

```
Input text → BERT encoder → [CLS] embeddings
→ Classification head (linear layer + softmax)
→ Output: Class probabilities
```

**Example: Sentiment Classification**

```
Text: "I absolutely loved this movie!"
BERT embeddings: contextualised representations of each word
Classification head trained on labelled data:
  [CLS] embedding → positive (confidence 0.92)
```

Fine-tuning is much faster than training from scratch (hours on GPU vs weeks) because BERT already understands language.

### Why BERT Works

- **Bidirectional:** Sees full context from both directions, understanding meaning deeply
- **Pre-trained:** Learned from billions of words, captured language patterns
- **Transferable:** Patterns learned on one dataset transfer to new tasks

BERT is best for:
- Text classification (sentiment, topic, intent)
- Named Entity Recognition (who/where/what)
- Question-answering (find answer span in text)
- Semantic similarity (compare two sentences)

---

## GPT: Generative Text Prediction

### Pre-training Task: Next Token Prediction

GPT is pre-trained on a different task: predict the next word (token).

**Example:**

```
Prompt: "The quick brown fox jumps"
Task: Predict next token → " over"
```

Trained on billions of words, GPT learns:
- Common word sequences (n-gram patterns, better generalised)
- Topic-specific language (medical papers, code, stories)
- Writing style

### Generation: Autoregressive Decoding

At inference, GPT generates text one token at a time:

```
Start: [START]
Predict: "The" → [START, The]
Predict: "quick" → [START, The, quick]
Predict: "brown" → [START, The, quick, brown]
... (repeat until [END] or max length)
```

Each prediction uses all previous tokens as context. This autoregressive nature makes GPT suited for generation tasks.

### Why GPT Works

- **Generative:** Designed from the ground up to produce text
- **Unidirectional:** Only sees left context (like human writing — you don't know what's next)
- **Scalable:** Larger models (GPT-3, GPT-4) show better zero-shot performance

GPT is best for:
- Text generation (stories, essays, code)
- Machine translation (with prompt engineering)
- Summarisation
- Dialogue (chatbots, question-answering)

---

## BERT vs GPT: When to Use Each

| Task | BERT | GPT | Why |
|---|---|---|---|
| Sentiment classification | ✓ | (inferior) | BERT understands meaning, GPT not trained for classification |
| Text generation | (inferior) | ✓ | GPT designed for generation, BERT not |
| Named Entity Recognition | ✓ | (inferior) | BERT has task-specific fine-tuning head, GPT would need prompt engineering |
| Machine translation | ~ | ✓ | GPT can be prompted; BERT lacks decoder |
| Question-answering (extractive) | ✓ | (inferior) | Find answer span in text; BERT stronger |
| Question-answering (generative) | (inferior) | ✓ | Generate answer; GPT stronger |

---

## Hugging Face: Making Transformers Accessible

**Hugging Face Transformers** is a library that provides pre-trained models and easy fine-tuning APIs. You don't need to understand all the transformer math — the library handles it.

### Zero-Shot Classification (Instant, No Fine-tuning)

```python
from transformers import pipeline

classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli"
)

result = classifier(
    "I absolutely love this movie!",
    candidate_labels=["positive", "negative"]
)
# Output: {'positive': 0.99, 'negative': 0.01}
```

No training needed. The model is pre-trained and used directly.

### Fine-tuning for Custom Classification

```python
from transformers import AutoModelForSequenceClassification, Trainer

# Load pre-trained BERT
model = AutoModelForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=2  # positive, negative
)

# Fine-tune on your data
trainer = Trainer(
    model=model,
    train_dataset=train_dataset,
    args=training_args
)
trainer.train()  # A few minutes on GPU
```

### Text Generation with GPT

```python
from transformers import pipeline

generator = pipeline(
    "text-generation",
    model="gpt2"
)

output = generator(
    "Once upon a time",
    max_length=50
)
# Generates a 50-token story starting with prompt
```

---

## Quick Check Questions — Part 4

**Question 4.1**: BERT is pre-trained on masked language modelling. GPT is pre-trained on next-token prediction. Why do these different pre-training tasks lead to different downstream performance?

**Sample Answer:**
Masked LM teaches BERT to understand meaning by seeing full context. Next-token prediction teaches GPT to generate plausible continuations. If you want to classify text (BERT's strength), you need to understand context — masked LM is ideal. If you want to generate text (GPT's strength), predicting the next token is directly analogous to your task.

**Question 4.2**: Fine-tuning BERT for sentiment classification takes 2 hours on a GPU. Training BERT from scratch takes 2 weeks. Why such a large difference?

**Sample Answer:**
Fine-tuning starts with a pre-trained BERT that already understands language from billions of words. Only the top classification layer needs to learn sentiment-specific patterns from your data (small dataset, simple task). Training from scratch must learn everything (tokenisation, grammar, vocabulary, semantic relationships, PLUS sentiment), requiring far more data and compute.

**Question 4.3**: You're building a customer support system. Should you use BERT or GPT? Explain your choice.

**Sample Answer:**
Depends on the task:
- **Classify tickets by urgency** → BERT. Fine-tune on labelled tickets, get high accuracy
- **Auto-generate responses** → GPT. Prompt GPT with ticket text, generate a response
- **Both?** Yes. Use BERT to classify urgency, route to GPT for response generation (urgent tickets get faster response templates)

---

## Hackathon Lens 🔨

You now understand the full stack: classical NLP (lesson 3.9), deep learning foundations (Part 1–2), Transformers (Part 3), and practical models (Part 4).

For the "Make It Click" hackathon:

1. **AI Tutor using Ollama** (optional, requires local setup):
   - Users ask questions about ML concepts
   - Ollama generates explanations with analogies
   - Streamlit UI for interaction
   - You understand the full pipeline now: how prompt → model → response

2. **Sentiment Analysis Dashboard**:
   - Upload reviews, BERT classifies sentiment in real-time
   - Visualise sentiment trends, most common words in positive/negative reviews
   - Integrates 3.9 (TF-IDF word analysis) + 3.10 (BERT classification)

3. **Text Generation App** (Story, Article, Code):
   - User provides a prompt
   - GPT generates a continuation
   - Users rate generations, refine prompts
   - Teaches prompt engineering

4. **Question-Answering Tool**:
   - Upload a document or paste text
   - Users ask questions
   - Model extracts or generates answers
   - Could use BERT (extractive) or GPT (generative)

5. **Bias Detective**:
   - Paste text
   - Analyze word embeddings from BERT
   - Detect gender/racial/other biases in language
   - Educational about real-world ML issues

Which excites you? Start collecting ideas!

---

## Summary

In this lesson, you've learned:

- **RNNs:** Process sequences step-by-step, but suffer from vanishing gradients
- **LSTMs/GRUs:** Add gates to preserve long-term information
- **Attention:** Directly attend to relevant parts of input, solving long-range dependencies
- **Transformers:** Process all tokens in parallel, enabling fast and scalable training
- **BERT:** Bidirectional, pre-trained on masked language modelling, best for understanding tasks
- **GPT:** Unidirectional, pre-trained on next-token prediction, best for generation
- **Hugging Face:** Makes these powerful models accessible with simple APIs
- **Fine-tuning:** Transfer learning from pre-trained models is fast and effective

You're now equipped to build state-of-the-art NLP systems. Proceed to studies.md to practice!
