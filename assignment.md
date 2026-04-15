# 3.10 NLP Advanced: Assignment — Building Production NLP Systems

**Persona:** You are an NLP engineer at a content moderation company. Your task: build and evaluate systems that keep platforms safe while respecting user privacy and expression. You'll work with BERT for understanding tasks and GPT for explanation generation.

---

## Exercise 1: Text Classification with BERT — Detecting Harmful Content

### Objective

Fine-tune a pre-trained BERT model to classify social media posts into categories:
- Helpful/positive
- Neutral
- Harmful/negative

Report detailed evaluation metrics and analyse where the model struggles.

### Requirements

1. **Dataset preparation:**
   - Collect or source 500+ labelled social media posts (or use a public dataset like HateExplain or SemEval)
   - Ensure balanced distribution across classes
   - Split into train (70%) / validation (15%) / test (15%)
   - Report class distribution

2. **Model selection and fine-tuning:**
   - Use bert-base-uncased as baseline
   - Fine-tune for 3–5 epochs with learning rate 2e-5
   - Use batch size 16 (or 8 if GPU memory limited)
   - Report training time and final validation loss

3. **Evaluation on test set:**
   - Overall accuracy
   - Per-class precision, recall, F1-score (for each class: helpful, neutral, harmful)
   - Confusion matrix (show as both numbers and heatmap)
   
   Example output:
   ```
                precision    recall  f1-score   support
        helpful       0.92      0.88      0.90       120
        neutral       0.85      0.82      0.83       95
        harmful       0.90      0.94      0.92       85
        
        accuracy                            0.88       300
   ```

4. **Error analysis:**
   - Find examples where the model predicted incorrectly (false positives, false negatives)
   - For each error type, identify the pattern:
     - What made the model confused? (ambiguous language, rare patterns, etc.)
     - Would a human also find it hard?
     - Is the label correct or is the data mislabeled?
   
   Document at least 5 concrete examples with explanations.

5. **Interpretation:**
   - Write a 1-page summary:
     - What does the model do well? (high-confidence correct predictions)
     - Where does it struggle? (misclassifications)
     - What class is hardest to predict? Why?
     - How would you improve the model? (more data, data augmentation, different architecture, etc.)

### Deliverables

- Cleaned, balanced dataset (CSV or Hugging Face Dataset format)
- Fine-tuned BERT model (saved checkpoint)
- Evaluation metrics (accuracy, per-class metrics, confusion matrix heatmap)
- Error analysis with 5+ examples
- 1-page interpretation and recommendations

---

## Exercise 2: Text Generation with GPT — Explaining Content Moderation Decisions

### Objective

Use a GPT model via Hugging Face to generate plain-English explanations of why content was flagged as harmful. Experiment with prompt engineering and temperature to understand how generation works.

### Requirements

1. **Generate explanations for moderation actions:**
   
   Given a post flagged as harmful, generate a user-friendly explanation. Examples:
   
   ```
   Flagged post: "I hope you get hit by a car"
   
   Generated explanation (temperature 0.3):
   "This post contains language wishing harm on others. Our policies prohibit 
    threats or expressions of violence. We've removed it to keep our community safe."
   
   Generated explanation (temperature 1.0):
   "This message includes an expression of physical harm toward a person. 
    Our community standards don't allow posts that threaten or encourage violence 
    against individuals. Content like this creates an unsafe environment."
   ```

2. **Temperature experimentation:**
   - Generate explanations at 3 temperature settings:
     - **Temperature 0.3:** Deterministic, conservative, repetitive
     - **Temperature 1.0:** Balanced, varied, natural
     - **Temperature 1.5:** Creative, diverse, sometimes off-topic
   
   Document how output changes at each temperature.

3. **Prompt engineering:**
   - Test 3 different prompt formulations and document outputs:
   
   **Prompt A (simple):**
   ```
   Explain why this post violates community guidelines: {post}
   ```
   
   **Prompt B (detailed):**
   ```
   You are a content moderator. Explain to the user, in 2-3 sentences, why this post was removed.
   Be empathetic but firm. Post: {post}
   ```
   
   **Prompt C (few-shot):**
   ```
   Here are examples of policy violations and explanations:
   
   Post: "I hate all people" → Explanation: "This expresses blanket hatred..."
   Post: "Let's discuss policy" → Explanation: "This is acceptable discussion..."
   
   Now explain this post: {post}
   ```
   
   For each prompt, report:
   - Output quality (does it explain well?)
   - Consistency (same post → similar explanations?)
   - Tone (appropriate for a moderation notice?)

4. **Evaluation:**
   - Generate explanations for 20 flagged posts at different temperatures/prompts
   - For each, rate:
     - Clarity (0–3: is it understandable?)
     - Fairness (0–3: does it sound reasonable?)
     - Actionability (0–3: does the user understand what went wrong and how to fix it?)
   
   Average scores across all 20 posts for each temperature/prompt combo.

5. **Analysis:**
   - What temperature produces the best explanations? Why?
   - Which prompt format works best? Why?
   - What are limitations of using GPT for this task? (hallucinations, inconsistency, bias, etc.)
   - How would you use these generated explanations in production? (direct display to users, human review, etc.)

### Deliverables

- 20 flagged posts (sample dataset)
- Generated explanations at 3 temperatures (60 total outputs)
- Temperature comparison table with quality scores
- Prompt engineering comparison with analysis
- 1-page recommendations for production deployment

---

## Exercise 3: Model Comparison — Classical vs Deep Learning

### Objective

Compare a classical approach (TF-IDF + logistic regression, from lesson 3.9) with a deep learning approach (BERT, from lesson 3.10) on the same classification task. Report metrics and make data-driven recommendations.

### Requirements

1. **Use the same dataset:**
   - Use the 500+ labelled posts from Exercise 1
   - Ensure identical train/test splits

2. **Classical baseline (TF-IDF + Logistic Regression):**
   - Vectorise text using TfidfVectorizer (max_features=5000)
   - Train logistic regression on train set
   - Evaluate on test set
   
   Code:
   ```python
   from sklearn.feature_extraction.text import TfidfVectorizer
   from sklearn.linear_model import LogisticRegression
   from sklearn.pipeline import Pipeline
   
   pipeline = Pipeline([
       ('tfidf', TfidfVectorizer(max_features=5000, stop_words='english')),
       ('logreg', LogisticRegression(max_iter=1000))
   ])
   
   pipeline.fit(X_train, y_train)
   score = pipeline.score(X_test, y_test)
   ```
   
   Report: accuracy, precision/recall/F1 per class, training time, prediction time

3. **Deep learning approach (BERT):**
   - Use fine-tuned BERT from Exercise 1
   - Report: accuracy, precision/recall/F1 per class, training time, prediction time

4. **Comparison table:**
   
   | Metric | Classical (TF-IDF + LR) | Deep Learning (BERT) |
   |---|---|---|
   | Test Accuracy | | |
   | Precision (harmful) | | |
   | Recall (harmful) | | |
   | F1 (harmful) | | |
   | Training time | | |
   | Inference time per sample | | |
   | Model size | | |
   | Data required (approx) | | |
   | GPU required? | | |

5. **Recommendation with justification:**
   
   Write a 2-paragraph recommendation:
   - **Paragraph 1:** Which approach is better overall? Why?
   - **Paragraph 2:** For a startup with limited resources (small labelled dataset, no GPU, limited budget), which approach would you recommend and why?
   
   Example structure:
   ```
   BERT achieves 4% higher accuracy and 8% higher recall on harmful content,
   but requires GPU training and 10x the data...
   
   For a startup just starting out, I recommend TF-IDF + Logistic Regression
   because... (cite specific numbers and constraints)
   ```

### Deliverables

- TF-IDF + logistic regression implementation and evaluation
- Comparison table (metrics, timing, resource usage)
- 2-paragraph recommendation with data-driven justification

---

## Assessment Rubric

| Criterion | Excellent (4) | Good (3) | Developing (2) | Incomplete (1) |
|-----------|---|---|---|---|
| **Exercise 1: Dataset** | 500+ examples, balanced classes, clean, well-documented | 300–500 examples, mostly balanced, documented | <300 examples or imbalanced | <100 examples or unusable |
| **Exercise 1: Training** | Fine-tuned successfully, training curves show convergence | Fine-tuned with minor issues, reasonable results | Training incomplete or results poor | Model doesn't train |
| **Exercise 1: Evaluation** | Full metrics reported (accuracy, per-class P/R/F1, confusion matrix) | Most metrics reported, confusion matrix present | Some metrics missing or incomplete | Only accuracy reported |
| **Exercise 1: Error analysis** | 5+ examples with thoughtful analysis, patterns identified | 3–4 examples, some patterns identified | 1–2 examples, minimal analysis | No error analysis |
| **Exercise 1: Interpretation** | Clear, specific insights; actionable recommendations | Good insights; recommendations present | Basic interpretation; vague recommendations | Minimal interpretation |
| **Exercise 2: Generation** | Explanations are clear, coherent, appropriate tone | Most explanations good; some issues | Explanations inconsistent or poor quality | Explanations incoherent |
| **Exercise 2: Temperature** | All 3 temperatures tested, clear differences shown | 2–3 temperatures tested, differences noted | Limited temperature testing | No temperature variation |
| **Exercise 2: Prompt engineering** | 3 prompts tested, clear comparison, insights drawn | 2–3 prompts tested, comparison present | 1 prompt tested or vague comparison | No prompt variation |
| **Exercise 2: Evaluation** | 20 posts, clarity/fairness/actionability scored, averaged | 15+ posts, most metrics scored | <15 posts or incomplete scoring | No evaluation |
| **Exercise 3: Classical model** | TF-IDF + logistic regression trained and evaluated | Model trains, evaluation mostly complete | Model trains but evaluation incomplete | Model doesn't train |
| **Exercise 3: Comparison** | Full table with all metrics, fair comparison | Most metrics present, mostly fair | Some metrics missing, comparison unclear | Incomplete comparison |
| **Exercise 3: Recommendation** | Clear winner identified, justified with numbers, addresses startup scenario | Recommendation present, mostly justified | Recommendation vague or poorly justified | No clear recommendation |
| **Code quality** | Clean, well-commented, functions are reusable | Mostly clean, some comments, generally clear | Minimal comments, some unclear sections | Unreadable or broken |
| **Final report** | All 3 exercises integrated into cohesive narrative, insights tied together | Exercises documented separately, insights present | Basic documentation, limited insights | Minimal documentation |

---

## Submission Checklist

**Exercise 1:**
- [ ] Dataset (CSV, 500+ labelled posts)
- [ ] Fine-tuned BERT model checkpoint
- [ ] Evaluation metrics (accuracy, per-class P/R/F1, confusion matrix heatmap)
- [ ] Error analysis (5+ examples with explanations)
- [ ] 1-page interpretation and recommendations

**Exercise 2:**
- [ ] 20 flagged posts (sample dataset)
- [ ] Generated explanations at 3 temperatures
- [ ] Temperature comparison table with quality scores
- [ ] Prompt engineering comparison (3 prompts tested)
- [ ] Analysis of results and production recommendations

**Exercise 3:**
- [ ] Classical baseline (TF-IDF + logistic regression) trained and evaluated
- [ ] Comparison table (all metrics, timing, resources)
- [ ] 2-paragraph recommendation with justification

**Final Report:**
- [ ] All three exercises documented and integrated
- [ ] Key insights summarised
- [ ] Recommendations for next steps (improving models, scaling, etc.)

---

## Tips for Success

1. **Exercise 1:**
   - Use a balanced dataset (equal examples per class) for clearer evaluation
   - Monitor validation loss to catch overfitting
   - Save model checkpoints frequently (every epoch)
   - Use confusion matrix to identify problem areas

2. **Exercise 2:**
   - Start with simple prompts, then iterate
   - Generate outputs multiple times per temperature (models are stochastic)
   - Note qualitative differences, not just scores
   - Be honest about limitations (hallucinations, inconsistency, etc.)

3. **Exercise 3:**
   - Keep train/test split identical for fair comparison
   - Report the same metrics for both models
   - Use same hardware/timing for fair speed comparison
   - Make recommendation based on YOUR startup scenario, not generic advice

4. **General:**
   - Document assumptions and choices as you go
   - Use version control (GitHub) if possible
   - Save outputs and visualisations
   - Write interpretations as you work, not after

---

## Learning Outcomes

By completing this assignment, you will:

- Master fine-tuning pre-trained transformers (BERT) for real tasks
- Understand prompt engineering and temperature's effect on generation
- Build practical NLP systems with evaluation and error analysis
- Make data-driven comparisons between approaches
- Translate model outputs into actionable business recommendations
- Practice the full machine learning workflow at production scale

This is advanced, real-world work. You're building systems that companies use! 🚀
