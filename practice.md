# 3.10 NLP Advanced: Three-Tier Practice — Build Deep Learning Models

This section offers three levels of hands-on practice using Google Colab with GPU. Start with Tier 1, progress to higher tiers as you build confidence.

**All practice happens in Google Colab notebooks. Open the practice notebooks from the course repository or create your own.**

---

## TIER 1 (Guided) — Zero-Shot Sentiment Analysis with Hugging Face

**Difficulty:** Beginner-friendly, no fine-tuning needed  
**Time:** 45–60 minutes  
**Outcome:** Sentiment classifier working on real data, observe edge cases

### Objective

Use a pre-trained BERT model (via Hugging Face) to classify sentiments of product reviews instantly, without any training.

### Why Zero-Shot Works

The model was pre-trained on billions of words and fine-tuned for classification on massive datasets. When you provide new task labels (positive/negative/neutral), it generalises to your data without retraining.

### Colab Notebook Steps

**Cell 1: Setup and Installation**
```python
# Install required libraries
!pip install transformers torch datasets evaluate

import torch
from transformers import pipeline
import pandas as pd

print(f"GPU available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Device: {torch.cuda.get_device_name(0)}")
```

**Cell 2: Load Pre-trained Classifier**
```python
# Load a zero-shot classification pipeline
# Uses facebook/bart-large-mnli model (large, accurate)
classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli",
    device=0 if torch.cuda.is_available() else -1  # GPU if available
)

print("✓ Classifier loaded successfully")
print(f"Model: facebook/bart-large-mnli")
print(f"Speed: ~500ms per review (first run includes model download)")
```

**Cell 3: Sample Product Reviews**
```python
# 20 real-looking product reviews (mixed quality)
reviews = [
    "This product is absolutely amazing! Best purchase ever. Highly recommend!",
    "Terrible quality. Broke after one week. Total waste of money.",
    "It's okay. Does what it says. Nothing special but functional.",
    "I love this so much. Five stars without question.",
    "Don't buy this. Poor materials, bad design. Very disappointed.",
    "Good value for the price. Happy with my purchase.",
    "Meh. It works but I expected better for this cost.",
    "Fantastic! Exceeded all my expectations. Worth every penny.",
    "Awful customer service. Product is fine but support is non-existent.",
    "Pretty decent. Would recommend to a friend.",
    "Disgusting. Arrived broken and customer service is useless.",
    "Love it. Using it every day. Great quality.",
    "Not as described. Picture looked nicer than the real thing.",
    "Brilliant purchase. Best in its category.",
    "Complete rubbish. Regret buying immediately.",
    "It's acceptable. Could be better, could be worse.",
    "Outstanding quality and fast shipping. Couldn't ask for more!",
    "Disappointing. Expected much better from this brand.",
    "Exceeded my expectations. Great product, great price.",
    "Useless. Doesn't work as advertised. Want a refund."
]

df = pd.DataFrame({"review": reviews})
print(f"Loaded {len(df)} reviews")
print("\nSample reviews:")
print(df.head(3))
```

**Cell 4: Define Sentiment Classifer**
```python
# Define sentiment labels
candidate_labels = ["positive", "negative", "neutral"]

# Create function to classify a single review
def classify_review(text, candidate_labels=candidate_labels):
    """
    Classify a single review's sentiment.
    
    Returns: (top_label, confidence, all_scores)
    """
    result = classifier(
        text,
        candidate_labels,
        multi_class=True  # Allow multiple labels (but we're not using it)
    )
    
    # Extract top prediction
    top_label = result['labels'][0]
    top_confidence = result['scores'][0]
    
    return top_label, top_confidence, dict(zip(result['labels'], result['scores']))

# Test on one review
test_review = reviews[0]
print(f"Test review: '{test_review}'")
label, confidence, all_scores = classify_review(test_review)
print(f"\nPredicted: {label} (confidence: {confidence:.3f})")
print(f"All scores: {all_scores}")
```

**Cell 5: Classify All Reviews**
```python
# Classify all reviews (this takes ~30 seconds for 20 reviews)
print("Classifying all reviews...")

results = []
for i, review in enumerate(df['review']):
    if i % 5 == 0:
        print(f"  Progress: {i+1}/{len(df)}")
    
    label, confidence, scores = classify_review(review)
    results.append({
        'review': review[:50] + '...' if len(review) > 50 else review,
        'sentiment': label,
        'confidence': confidence,
        'positive_score': scores['positive'],
        'negative_score': scores['negative'],
        'neutral_score': scores['neutral']
    })

results_df = pd.DataFrame(results)
print("\n✓ Classification complete!")
print(results_df)
```

**Cell 6: Analyse Results**
```python
import matplotlib.pyplot as plt

# Sentiment distribution
sentiment_counts = results_df['sentiment'].value_counts()
print("Sentiment distribution:")
print(sentiment_counts)

# Visualise
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Bar chart: sentiment counts
sentiment_counts.plot(kind='bar', ax=axes[0], color=['green', 'red', 'gray'])
axes[0].set_title('Sentiment Distribution')
axes[0].set_ylabel('Count')
axes[0].set_xlabel('Sentiment')
plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=45)

# Scatter: confidence vs sentiment
colors = {'positive': 'green', 'negative': 'red', 'neutral': 'gray'}
for sentiment in ['positive', 'negative', 'neutral']:
    mask = results_df['sentiment'] == sentiment
    axes[1].scatter(
        results_df[mask].index,
        results_df[mask]['confidence'],
        label=sentiment,
        color=colors[sentiment],
        s=100,
        alpha=0.7
    )

axes[1].set_title('Confidence per Review')
axes[1].set_ylabel('Confidence')
axes[1].set_xlabel('Review Index')
axes[1].legend()
axes[1].set_ylim([0, 1])

plt.tight_layout()
plt.savefig('sentiment_analysis.png', dpi=100, bbox_inches='tight')
plt.show()

print("Visualisation saved as 'sentiment_analysis.png'")
```

**Cell 7: Observe Edge Cases**
```python
# Find reviews where the model was uncertain (low confidence)
uncertain = results_df[results_df['confidence'] < 0.7].sort_values('confidence')
print("Uncertain predictions (confidence < 0.7):")
print(uncertain[['review', 'sentiment', 'confidence']])

# Discuss:
# - Which reviews are ambiguous? Why?
# - Did the model make mistakes? Which ones?
# - How could you improve classification?

print("\n" + "="*60)
print("Discussion Questions:")
print("="*60)
print("1. Which reviews are hardest to classify? Why?")
print("2. Did any predictions surprise you? Which ones?")
print("3. How could you improve accuracy?")
print("   Hint: Fine-tuning on domain-specific data, prompt engineering, ensemble methods")
```

**Cell 8: Try It Yourself — Classify Your Own Reviews**
```python
# Try It Yourself 🔧
# 
# Paste your own reviews below and classify them!

my_reviews = [
    # Paste your reviews here
    "This is a test review.",
    # Add more...
]

print("Classifying your reviews...\n")
for review in my_reviews:
    label, confidence, scores = classify_review(review)
    print(f"Review: '{review}'")
    print(f"Sentiment: {label} (confidence: {confidence:.3f})")
    print()
```

---

## TIER 2 (Partial) — Fine-Tune BERT for Custom Classification

**Difficulty:** Intermediate — some code provided, some blanked  
**Time:** 90–120 minutes  
**Outcome:** BERT fine-tuned for custom task, understand training loop

### Objective

Fine-tune a pre-trained BERT model on your own labelled dataset. Instead of zero-shot classification, you'll teach BERT your specific task.

### Dataset Preparation

Create a CSV with two columns:

```csv
text,label
"I absolutely love this product!",1
"This is garbage. Don't buy.",0
"It's okay I guess.",1
"Worst purchase ever.",0
...
```

Where label = 1 (positive) or 0 (negative).

### Colab Notebook Steps

**Cell 1–2: Setup (same as Tier 1)**

**Cell 3: Load Data**
```python
from datasets import load_dataset
import pandas as pd
from sklearn.model_selection import train_test_split

# Load your CSV
df = pd.read_csv('reviews_labeled.csv')

print(f"Loaded {len(df)} reviews")
print(f"Label distribution:")
print(df['label'].value_counts())

# Split train/test (80/20)
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

print(f"\nTrain: {len(train_df)}, Test: {len(test_df)}")
```

**Cell 4: Load Pre-trained BERT**
```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2  # binary classification: positive/negative
)

# Move to GPU
if torch.cuda.is_available():
    model = model.to('cuda')

print(f"✓ Loaded {model_name}")
print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
```

**Cell 5: Tokenise Data**
```python
# BLANK: Tokenise training and test data
# Hint: Use tokenizer(..., padding=True, truncation=True, return_tensors='pt')
# Your code here:
# train_encodings = tokenizer(train_df['text'].tolist(), ..., ...)
# test_encodings = tokenizer(test_df['text'].tolist(), ..., ...)

print(f"Train tokens shape: {train_encodings['input_ids'].shape}")
```

**Cell 6: Create PyTorch Datasets**
```python
from torch.utils.data import TensorDataset, DataLoader

# BLANK: Create TensorDatasets from encodings and labels
# Your code here:
# train_dataset = TensorDataset(
#     train_encodings['input_ids'],
#     train_encodings['attention_mask'],
#     torch.tensor(train_df['label'].values)
# )

train_dataloader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_dataloader = DataLoader(test_dataset, batch_size=16)

print(f"Batches per epoch: {len(train_dataloader)}")
```

**Cell 7: Training Loop (Partially Blanked)**
```python
from torch.optim import AdamW
from torch.nn.functional import cross_entropy

optimizer = AdamW(model.parameters(), lr=2e-5)
epochs = 3

print("Starting training...\n")

for epoch in range(epochs):
    print(f"Epoch {epoch+1}/{epochs}")
    
    # BLANK: Implement training loop
    # Hints:
    # - For each batch in train_dataloader:
    #   - Move batch to GPU
    #   - Forward pass: outputs = model(input_ids, attention_mask=attention_mask)
    #   - Compute loss: loss = cross_entropy(outputs.logits, labels)
    #   - Backward: loss.backward()
    #   - Optimizer step: optimizer.step() and optimizer.zero_grad()
    #   - Print loss every N batches
    # Your code here:
    
    print(f"  Train loss: {avg_loss:.3f}")
    print()

print("✓ Training complete!")
```

**Cell 8: Evaluate on Test Set**
```python
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

model.eval()
predictions = []
actuals = []

with torch.no_grad():
    for batch in test_dataloader:
        input_ids, attention_mask, labels = batch
        if torch.cuda.is_available():
            input_ids, attention_mask, labels = input_ids.to('cuda'), attention_mask.to('cuda'), labels.to('cuda')
        
        outputs = model(input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        predictions.extend(preds)
        actuals.extend(labels.cpu().numpy())

# Compute metrics
accuracy = accuracy_score(actuals, predictions)
precision, recall, f1, _ = precision_recall_fscore_support(actuals, predictions, average='binary')
cm = confusion_matrix(actuals, predictions)

print(f"Accuracy: {accuracy:.3f}")
print(f"Precision: {precision:.3f}")
print(f"Recall: {recall:.3f}")
print(f"F1: {f1:.3f}")
print(f"\nConfusion Matrix:")
print(cm)
```

**Cell 9: Save Your Model**
```python
# Save to Google Drive
from google.colab import drive
drive.mount('/content/drive')

model.save_pretrained('/content/drive/My Drive/models/fine_tuned_bert')
tokenizer.save_pretrained('/content/drive/My Drive/models/fine_tuned_bert')

print("✓ Model saved to Google Drive")
```

---

## TIER 3 (Open Challenge) — Custom Text Classification Task

**Difficulty:** Advanced — you design the full pipeline  
**Time:** 120–180 minutes  
**Outcome:** Production-ready classifier, full evaluation

### Objective

Choose a text classification task of your choice. Build a complete pipeline: dataset preparation, model selection, training, evaluation, and interpretation.

### Task Ideas

1. **News categorisation:** Classify news articles by topic (politics, sports, business, entertainment)
2. **Toxicity detection:** Classify social media comments as toxic or non-toxic
3. **Review rating prediction:** Predict if a review is 1–3 stars (negative) or 4–5 stars (positive)
4. **Intent classification:** For customer support, classify queries by intent (billing, technical, refund)
5. **Spam detection:** Classify emails/messages as spam or legitimate

### Steps

1. **Prepare your dataset:**
   - Collect or use a public dataset (e.g., AG News, toxicity datasets from Kaggle)
   - Create a CSV with columns: text, label
   - Minimum 500 examples (ideally 1,000+)

2. **Choose your model:**
   - **BERT:** Best for classification (balanced performance/speed)
   - **DistilBERT:** Faster, smaller (70% size, 95% performance)
   - **RoBERTa:** Improved BERT (usually 1–2% better accuracy)

3. **Train the model:**
   - Use Tier 2 code as a template
   - Train for 3–5 epochs
   - Monitor validation loss to avoid overfitting

4. **Evaluate thoroughly:**
   - **Accuracy:** Overall correctness
   - **Per-class precision/recall/F1:** How well each class is predicted
   - **Confusion matrix:** Where errors occur
   - **ROC curve:** Trade-off between true positive and false positive rates

5. **Interpret results:**
   - Which classes are easy to predict? Which are hard?
   - What kinds of examples does the model get wrong?
   - How would you improve performance? (more data, different model, better preprocessing, etc.)

6. **Optional: Compare approaches**
   - Fine-tune a smaller model (DistilBERT) and compare to BERT
   - Train a classical model (TF-IDF + logistic regression from 3.9) and compare
   - Which approach is best for your task? Why?

### Rubric

- ✓ Dataset prepared and explored (distribution, size, examples)
- ✓ Model trained with clear code (learning curves, loss over time)
- ✓ Evaluation metrics reported (accuracy, per-class precision/recall/F1, confusion matrix)
- ✓ Confusion matrix interpreted (which errors are common, why?)
- ✓ Interpretable insights (what did the model learn, what confuses it?)
- ✓ Recommendations for improvement (specific, actionable)

---

## Optional: Local LLM with Ollama (Requires Local Setup)

If you completed the optional Ollama installation in setup.md, try this extension:

**Objective:** Build a simple Python script that talks to a local LLM

**On your laptop (NOT in Colab):**

```python
import ollama

# Generate a response
response = ollama.generate(
    model="phi3",  # Or llama2, mistral, etc.
    prompt="Explain machine learning in one sentence.",
    stream=False
)

print(response['response'])
# Output: "Machine learning is a field of AI where computers learn patterns..."
```

**Build a concept explainer:**

```python
def explain_ml_concept(term):
    """Explain an ML concept in plain English."""
    prompt = f"""
    Explain '{term}' as if talking to a beginner who has no ML background.
    Use a simple analogy. Keep to 2-3 sentences.
    """
    
    response = ollama.generate(
        model="phi3",
        prompt=prompt,
        stream=False
    )
    
    return response['response']

# Test
print(explain_ml_concept("neural network"))
print()
print(explain_ml_concept("loss function"))
print()
print(explain_ml_concept("overfitting"))
```

This directly powers the "Local LLM Tutor" hackathon app idea!

---

## Choosing Your Tier

- **Tier 1:** Quick wins, understand zero-shot capability, see state-of-the-art in action
- **Tier 2:** Learn the fine-tuning pipeline, understand how to adapt pre-trained models
- **Tier 3:** Full ownership, real-world project, portfolio-worthy work

**Recommended path:** Tier 1 → Tier 2 → Tier 3, or focus on one based on your goals.

All tiers use Google Colab (no local installation), so focus on learning, not setup!
