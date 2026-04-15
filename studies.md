# 3.10 NLP Advanced: Studies & Practice — Hands-On Exercises (60 min total)

Complete all three tasks. Each task includes a scenario, mini-exercises with sample answers, and reflection questions.

---

## TASK 1: RNNs AND SEQUENTIAL DATA (20 min)

### Scenario

You're a data scientist at a financial trading firm. Your job: analyse news headlines in sequence to detect market sentiment shifts. The **order and context of words matters enormously**. For example:

- "profit margins strong and rising" → positive sentiment
- "profit margins weak and declining" → negative sentiment

A model that ignores word order or forgets context will fail.

---

### Mini-Exercise 1A: Why Sequence Matters

**Your task:** A standard neural network processes each word independently (Bag of Words). An RNN processes them in sequence, maintaining a "memory" of previous words. Explain why sequence matters for sentiment in this sentence:

```
"The product was good, but the service was terrible."
```

What would a word-bag model miss?

**Sample Answer:**

**Word-Bag approach:**
- Good words: "good"
- Bad words: "terrible"
- Sentiment: 50% positive (1 good word), 50% negative (1 bad word)
- Final prediction: Neutral (balanced)

**RNN approach:**
- Read "The product was good" → memory: "Product is positive"
- Read "but the service was terrible" → memory: "Product positive, BUT service negative. Overall: NEGATIVE"
- Final prediction: Negative (the "but" flips the overall sentiment)

**What bag misses:**

The crucial word "but". In English, "X but Y" means Y dominates. Bag of Words treats "good" and "terrible" equally, ignoring the structure that makes "terrible" the final verdict. An RNN naturally captures this through sequential processing.

---

### Mini-Exercise 1B: Long-Range Dependencies and Gradients

**Your task:** An RNN is asked to predict the last word in:

```
"I grew up in France, so my native language is ___"
```

Why might the RNN struggle with this if the relevant context (France) is many steps back? (Hint: think about gradients during training.)

**Sample Answer:**

**The problem:** "France" is at position 4. "language is ___" is at position 10+. That's 6+ steps of propagation.

During training, the model learns: "If you see France early, predict a Romance language at the end." The error signal travels backward through 6+ timesteps.

**Gradient vanishing:** At each step backward, the gradient is multiplied by a small factor (typically < 1). After 6 steps: 0.8^6 ≈ 0.26. After 20 steps: 0.8^20 ≈ 0.0000011. The gradient nearly disappears.

**Result:** The RNN can't learn the connection between "France" and "language" because the learning signal doesn't reach backward to where "France" is. This is the vanishing gradient problem.

**Solution:** LSTMs and GRUs fix this with gates that let important information (like "France") persist on the "memory highway" without being diluted by intermediate words.

---

### Mini-Exercise 1C: Reflection — LSTM Gates

**Your task:** In plain English, what is the difference between an LSTM and a standard RNN? What problem does the LSTM solve?

**Sample Answer:**

**Standard RNN:**
- One memory state
- At each word, the entire state is overwritten based on current input and old state
- Information from early words can be "forgotten" as new words overwrite the memory
- Gradients vanish over long sequences

**LSTM:**
- Multiple gates control information flow
- **Forget gate:** Actively decides what to keep/discard from old state
- **Input gate:** Decides what new information to add
- **Output gate:** Decides what to expose to the next layer
- Information can persist unchanged through many timesteps if the forget gate says "keep it"

**Problem solved:**
LSTMs solve vanishing gradients. Important information (like "France") can flow directly through the memory cell without being modified, so error signals can backpropagate over long distances. Gradients stay strong, enabling learning of long-range dependencies.

---

## TASK 2: ATTENTION AND TRANSFORMERS (20 min)

### Scenario

You're building a customer support chatbot. When a user asks:

```
"I bought the blue one last week, can I return it?"
```

The model needs to understand that "it" refers to "the blue one" (the product), not "last week" (the time). This requires **understanding relationships between distant words** — a task where attention excels.

---

### Mini-Exercise 2A: How Attention Solves Ambiguity

**Your task:** For the sentence: "The animal didn't cross the street because it was too tired"

Which word does "it" most likely refer to? How would attention help the model figure this out?

**Sample Answer:**

**Grammatically ambiguous:** "it" could refer to "the animal" or "the street" (both nouns).

**Semantically clear:** Animals get tired, streets don't. "it" = "the animal".

**How attention helps:**

When processing the word "it", attention computes a query: "Which noun does 'it' refer to?"

Attention weights:
- "animal": 0.70 (nouns, living things, can be tired) → HIGH
- "street": 0.15 (noun, but can't be "tired") → MEDIUM
- "tired": 0.10 (describes the state, relevant) → LOW
- "the", "didn't", "because": ~0.00 (function words)

The model focuses attention on "animal", inferring "it" → "the animal". It bypasses sequence distance (could be many words between "animal" and "it"), directly attending to the relevant word.

---

### Mini-Exercise 2B: Parallel Processing and Long Documents

**Your task:** Transformers process all words simultaneously (in parallel) while RNNs process one at a time. What are the practical implications for:

1. **Training speed on a GPU**
2. **Handling very long documents**

**Sample Answer:**

**1. Training speed:**

**RNN:** Process 512-word document:
- Word 1 → compute
- Word 2 → compute (waits for word 1)
- Word 3 → compute (waits for word 2)
- ... 512 sequential steps

Even on a GPU, you're executing 512 timesteps sequentially. Batching helps (process 32 documents at once), but each document is still sequential.

**Transformer:** Process 512-word document:
- All 512 words → compute simultaneously
- One set of matrix multiplications processes all positions at once

On GPU, this is ~100x faster for this size. This speedup enabled training on billions of words, leading to better models.

**2. Long documents:**

**RNN:** 50,000-word book means 50,000 sequential steps. Gradients vanish, long-range dependencies are lost. LSTMs help but still struggle.

**Transformer:** Still 50,000 positions, but attention can connect position 1 directly to position 50,000 without sequential bottleneck. Trade-off: attention is O(n^2) in memory, so very long documents still hurt, but not as badly as RNNs.

---

### Mini-Exercise 2C: Reflection — Positional Encoding

**Your task:** What is positional encoding and why do Transformers need it (while RNNs don't)?

**Sample Answer:**

**Positional encoding:** Adding information about each word's position (1st, 2nd, 3rd, etc.) to its embedding.

Example:
```
Word: "dog"  Embedding: [0.5, -0.3, 0.8, ...]
Position: 5   Positional encoding: [0.1, 0.2, -0.1, ...]
Combined:     [0.6, -0.1, 0.7, ...]
```

**Why RNNs don't need it:**

RNNs are **inherently sequential**. Position is encoded through the sequence:
- Process position 1 first
- Position 2 processes output from position 1
- Position 3 processes output from position 2

Each position naturally "knows" its order.

**Why Transformers need it:**

Transformers process **all positions in parallel**. Without positional encoding:
- "dog cat" and "cat dog" look identical (same words, same position indices)
- The model has no way to know word order

Positional encoding is a signal that says: "This 'dog' is at position 3. That 'dog' is at position 8. They're different instances."

---

## TASK 3: BERT VS GPT (20 min)

### Scenario

You're advising a startup on which pre-trained model to use for two products:

1. **Product A:** A tool that automatically classifies customer support tickets by urgency (urgent/normal/low)
2. **Product B:** A tool that writes first-draft email replies to customer complaints

For each, is BERT or GPT the better choice?

---

### Mini-Exercise 3A: Comparing BERT and GPT

**Your task:** Fill in the table:

| | BERT | GPT |
|---|---|---|
| Reading direction | | |
| Pre-training task | | |
| Best for (understanding/generation) | | |
| Example tasks | | |

**Sample Answers:**

| | BERT | GPT |
|---|---|---|
| Reading direction | **Bidirectional** (reads whole sentence at once) | **Unidirectional** (reads left-to-right) |
| Pre-training task | **Masked language modelling** (predict masked words) | **Next-token prediction** (predict next word) |
| Best for | **Understanding** (classification, NER, QA) | **Generation** (writing, summarisation, dialogue) |
| Example tasks | Sentiment classification, spam detection, entity recognition, paraphrase similarity | Story writing, code generation, machine translation, chatbots |

---

### Mini-Exercise 3B: Pre-training and Transfer Learning

**Your task:** Fine-tuning BERT for sentiment classification takes 2-3 hours on a GPU and achieves 94% accuracy. Training a BERT-sized model from scratch achieves only 78% accuracy with the same data and compute. What does this tell you about the value of pre-trained language models?

**Sample Answer:**

This demonstrates **massive value of pre-training and transfer learning**.

**Why the difference?**

1. **Pre-training advantage:** BERT trained on 3+ billion words learned general English patterns:
   - Vocabulary and spelling
   - Grammar and syntax
   - Semantic relationships (synonyms, opposites)
   - Common collocations and idioms

2. **Task-specific fine-tuning:** Your sentiment task only needs to learn:
   - Which words/patterns indicate positive vs negative sentiment
   - The classification head (simple linear layer)
   - Both learned quickly from 2-3 hours on small labeled dataset

3. **From-scratch disadvantage:** A fresh model must learn EVERYTHING:
   - All vocabulary and spelling (wasteful, noise)
   - All grammar patterns (mostly irrelevant to sentiment)
   - Then finally, sentiment-specific patterns
   - Much harder with limited data and compute

**Key insight:** Pre-trained models are worth billions because they eliminate redundant learning. Transfer learning is one of the most valuable tools in modern ML.

---

### Mini-Exercise 3C: Reflection — Ethical Concerns

**Your task:** Large language models like GPT have significant limitations and risks. Name three ethical or practical concerns and explain what they are.

**Sample Answer:**

**Concern 1: Hallucinations (Fabrication)**
- GPT sometimes generates confident-sounding but entirely false information
- Example: "GPT says Einstein won the Nobel Prize in 1895" (wrong year, wrong field)
- Risk: Systems confidently misleading users

**Concern 2: Bias from Training Data**
- Trained on internet text, which contains historical biases (gender, race, profession)
- Example: "nurse" → more female, "engineer" → more male, reflecting outdated patterns
- Risk: Perpetuating or amplifying discrimination in hiring, content moderation, etc.

**Concern 3: Misuse in Generating Misinformation**
- GPT can generate convincing fake news, spam, phishing emails, disinformation campaigns
- Example: Malicious actors using GPT to create thousands of fake social media profiles spreading false health claims
- Risk: Undermining information integrity at scale

**Other concerns:** Copyright infringement (training on copyrighted works), environmental cost (training large models uses massive compute), security (adversarial prompts), concentration of power (only large companies can afford to train).

---

## Learning App Idea 🔨

**Connection to hackathon:**

You've now learned the full pipeline: classical NLP (3.9) → deep learning (3.10). Your hackathon project should teach someone else one of these concepts.

**Specific ideas tying 3.10 content:**

1. **"BERT Explained Visually"**: Interactive Streamlit app showing:
   - Input text and how BERT tokenises it
   - Heatmap of attention weights (which words attend to which)
   - Final embeddings visualised in 2D (t-SNE projection)
   - User can input their own text and see real BERT attention

2. **"Prompt Engineering Playground"**: GPT interface where:
   - Users input a prompt ("Once upon a time...")
   - Show 3 different temperature settings (0.5, 1.0, 1.5) generating different outputs
   - Explain why temperature affects creativity
   - Teach that AI outputs depend on how you ask

3. **"Local LLM Tutor" (using Ollama)**: Text-based chatbot where:
   - Users ask questions: "What is a transformer?"
   - Ollama generates plain-English explanations
   - Built-in examples and analogies
   - Users rate responses (feedback for learning)

4. **"Sentiment Analysis Over Time"**: Upload movie reviews from different years:
   - BERT classifies sentiment for each
   - Dashboard shows sentiment trends (e.g., "Are recent reviews more positive?")
   - Combines 3.9 (TF-IDF word analysis) + 3.10 (BERT classification)

5. **"Bias Detective"**: Educational tool showing:
   - Input: Word pairs or sentences
   - Output: How "biased" they are according to embeddings
   - Example: "doctor"-"he" vs "doctor"-"she" distances
   - Teach that AI encodes real-world biases

---

## Bring These to Your Next Session

- Your answer to Exercise 3A (BERT vs GPT table)
- One real-world example where you'd use BERT and one where you'd use GPT
- Your thoughts on the ethical concerns (3C reflection)
- A sketch or description of your hackathon app idea

Next: Complete **practice.md** for guided exercises with Colab notebooks and Hugging Face, or jump to **assignment.md** if you want a challenge.
