# Hackathon Activity: "Make It Click" — Build a Learning App

## Opening

Congratulations on completing **M3: Machine Learning & GenAI**. Over 10 modules, you've gone from probability basics all the way to BERT and GPT. You've built classifiers, understood deep learning, and worked with the most powerful language models available.

Now it's time to pay it forward. Your challenge: **Build an app that explains one of these concepts to a complete beginner — someone with no ML background — in a way that makes them say, "Oh, I actually get it now."**

The best learning apps won't just teach. They'll make complex ideas *click*.

---

## The Challenge

### What Counts as an App?

Your "app" can be:
- **Streamlit web app** (recommended — easiest, interactive, shareable)
- **Gradio interface** (fast, good for demos)
- **Interactive Jupyter notebook** (with widgets, runs in Google Colab)
- **Any format where a non-technical person can interact without seeing code**

The key: **a non-technical person can use it without reading or writing code.**

### What's the Goal?

Pick **one concept from this entire module** and build something that teaches it. Examples:

1. **Interactive K-Means Visualiser** 
   - User adjusts K slider (number of clusters)
   - Drops data points on canvas
   - Watches centroids move and clusters form
   - "Ah! The algorithm is just finding centre points of groups!"

2. **Bias-Variance Playground**
   - Slider to adjust model complexity (underfitting ↔ overfitting)
   - Watch training vs test error curves shift in real-time
   - "So simpler models generalise better. More complex fits the data but breaks on new stuff."

3. **Local LLM Tutor** (using Ollama)
   - Users type questions about any ML topic from the course
   - Local language model generates plain-English explanations with analogies
   - "I can ask the AI anything and it explains it simply. Now I understand transformers!"

4. **TF-IDF "What Makes This Unique?" Tool**
   - User pastes any text
   - Highlights the most distinctive words (using TF-IDF scores)
   - Explains which words are rare in the general corpus vs common
   - "These words are super specific to this text. That's why search engines rank it high."

5. **Train Your First Model — Guided Experience**
   - User uploads a CSV file
   - Picks a target column to predict
   - App trains a simple model and shows results
   - Explains accuracy, precision, recall in plain English
   - "I actually trained a model! And I understand what those metrics mean!"

6. **Probability Simulator**
   - Flip coins, watch probability converge to 0.5 (Law of Large Numbers)
   - Roll dice, visualise distribution
   - Draw cards from a deck
   - "As I do more trials, the average stabilises. That's why big data is powerful!"

7. **Word Embedding Explorer**
   - User types a word ("king")
   - Finds similar words ("queen", "prince", "royal")
   - Shows vector relationships ("king" - "man" + "woman" ≈ "queen")
   - Visualises 2D projection of semantic space
   - "Words that mean similar things are close together! That's what embeddings capture."

8. **Attention Visualiser (for Transformers)**
   - User pastes a sentence
   - Heatmap shows which words the model attends to when processing each word
   - "The model is looking back at relevant context. That's how it understands meaning!"

9. **Sentiment Analysis Demo**
   - User types a review
   - App classifies sentiment (positive/negative/neutral) in real-time
   - Shows confidence percentage
   - Explains which words pushed the decision
   - "This word made it positive. This word made it negative."

10. **Spam Detector**
    - User pastes an email
    - Classifies as spam or not
    - Explains why (shows characteristic words)
    - User learns patterns: certain words are spam signals
    - "Now I see why certain emails end up in spam!"

---

## Team Structure

- **3–4 learners per team** (self-select)
- One person can serve as "lead" but keep it flat — everyone contributes

### Suggested Roles (Flexible)

- **Product Owner:** Decides what the app teaches, writes user stories
- **Data/ML Engineer:** Builds the model or pipeline
- **Frontend/UX:** Builds the Streamlit/Gradio interface
- **Demo/Storyteller:** Plans the 5-minute demo, tells the story

Everyone should understand the concept and be able to explain it.

---

## Timeline

- **Day 1 (morning):** Form teams, decide on concept, plan the app
- **Day 1 (afternoon):** Build the MVP (minimum viable product)
- **Day 2 (morning):** Polish, test, prepare demo
- **Day 2 (afternoon):** Demos and judging (5 min per team + 2 questions)

---

## Technology Stack (Recommendations)

### Streamlit (Recommended)
```bash
pip install streamlit
```

Simple app in 20 lines:
```python
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.title("K-Means Visualiser")

k = st.slider("Number of clusters", 1, 10, 3)
# ... your code ...

st.write(f"You selected k={k}")
```

Then run: `streamlit run app.py`

### Gradio
```bash
pip install gradio
```

Even faster for demos:
```python
import gradio as gr

def classify(text):
    return "positive"  # your model here

gr.Interface(fn=classify, inputs="text", outputs="text").launch()
```

### Jupyter Widgets (for Colab)
```python
from ipywidgets import interact, IntSlider

@interact
def plot_sine(frequency=IntSlider(1, 1, 10)):
    # Plot updates as slider moves
```

### Ollama (for Local LLM)
Already covered in lesson and setup. Pull a model, integrate into your app.

---

## Demo Format

**Each team gets 5 minutes:**

1. **Problem statement (30 sec):** "We teach beginners about [concept]"
2. **Live demo (3 min):** Show the app working, play with it
3. **Explanation (1 min):** Explain one design choice (why interactive, why this analogy, etc.)
4. **Audience questions (2 min):** Take 2 questions

**Judging immediately after all demos.**

---

## Judging Criteria (100 points total)

**Clarity (40 points):** Would a non-technical person understand the concept after using your app?
- 40: Crystal clear. Even a 10-year-old would get it.
- 30: Clear. Concept is well-taught.
- 20: Okay. Some aspects confusing.
- 10: Confusing. Doesn't explain well.

**Interactivity (30 points):** Can the user actually *do* something, or are they just reading?
- 30: Fully interactive. User drives the learning (sliders, inputs, experiments).
- 20: Mostly interactive (some interaction, some reading).
- 10: Minimal interaction (mostly display, little user control).
- 0: Not interactive (just text/static visuals).

**Creativity (20 points):** Is the approach original and engaging?
- 20: Novel idea, fresh take on teaching the concept.
- 15: Good mix of standard + creative elements.
- 10: Standard approach but well-executed.
- 5: Generic or uninspired.

**Technical Execution (10 points):** Does it work without crashing?
- 10: Polished, no errors, runs smoothly.
- 7: Mostly works, minor glitches.
- 5: Works but rough around edges.
- 0: Broken or non-functional.

---

## Prizes (Optional)

Suggest:
- **Certificate** for all participants (completion)
- **LinkedIn feature** for top 3 teams (showcase skills)
- **"Best App" award** for winning team
- **Top app gets added to course resources** for future cohorts (portfolio item!)

---

## Concept Ideas: Map to the Course

Here's how to pick your concept by module:

**Probability & Statistics (M1–M2):**
- Probability simulator (coin flips, dice rolls)
- A/B testing visualiser (see significance emerge)

**Machine Learning Basics (M3.1–M3.5):**
- K-Means visualiser
- Decision tree builder (user creates splits, sees results)
- Bias-variance playground
- Linear regression playground (adjust slope, watch fit)

**Advanced ML (M3.6–M3.8):**
- Random forest visualiser
- Gradient descent step-by-step
- Neural network layer visualiser

**NLP Classical (3.9):**
- TF-IDF explorer (which words are unique to a document?)
- Bag of words vs embeddings comparison
- Sentiment analyser
- Spam detector

**NLP Deep Learning (3.10):**
- Word embedding explorer (see semantic relationships)
- Attention visualiser (what does the model focus on?)
- Local LLM tutor (talk to Ollama about concepts)
- Sentiment analyser with BERT

---

## Red Thread: Your "Learning App Ideas" Notes

Throughout this course, you've been collecting "Learning App Ideas" in your notes. **This hackathon is where you execute the best one.**

Go back through your notes. Which idea excited you most? Which concept do you think you can teach most clearly? That's your hackathon focus.

---

## Connection to Careers

Building an app that explains complex technical concepts clearly is **one of the most valued skills in data science, ML, and AI.**

Why?

1. **Technical leaders must communicate.** Most ML roles involve explaining models to non-technical stakeholders (business, regulators, users).

2. **Teaching cements learning.** By building this app, you prove you truly understand the concept. Employers know: if you can teach it, you deeply know it.

3. **Portfolio item.** This app goes on GitHub, your portfolio, LinkedIn. Hiring managers will look at it and think: "This person can bridge technical and non-technical. We need them."

4. **Differentiation.** Most data scientists build models. Few build tools that teach others. You're in the latter group.

---

## Example: "Make It Click" Apps (Inspiration)

These are NOT prescriptive — build your own!

### Example 1: Interactive K-Means
```
User action: Drags 5 points onto canvas
            Adjusts K slider from 1 to 5
            
App response: Visualises centroids moving
             Clusters color-coded
             Shows distance from point to nearest centroid
             
Teachable moment: "The algorithm is just finding the centre of each group!"
```

### Example 2: Local LLM Tutor
```
User: Types "What's a neural network?"
App: Generates explanation via Ollama
     "A neural network is like a decision tree that learned from examples.
      Each neuron is a small decision. Connected together, they make complex decisions."
     
User: Follows up "How does backpropagation work?"
App: "Imagine walking down a mountain in fog. You feel the slope, step downward.
     Backprop is the same: calculate gradients (slopes), step in that direction."
     
Teachable moment: "I can ask anything and get a plain-English answer!"
```

### Example 3: Sentiment Analysis with Explanation
```
User: Pastes review "Best product ever! Worth every penny!"
App: Classifies as POSITIVE (confidence 95%)
     Highlights:
       - "Best" → strong positive word (+0.8)
       - "product" → neutral (+0.0)
       - "Worth" → positive (+0.6)
       
Teachable moment: "I see which words triggered the sentiment!"
```

---

## Technical Resources

### Streamlit
- [Streamlit docs](https://streamlit.io)
- [Streamlit gallery](https://streamlit.io/gallery) — see examples
- [Quick reference](https://docs.streamlit.io/library/api-reference)

### Gradio
- [Gradio docs](https://www.gradio.app)
- [Examples](https://github.com/gradio-app/gradio/tree/main/demos)

### Libraries You've Already Used
- **scikit-learn:** K-means, logistic regression, TF-IDF
- **transformers:** BERT, GPT for sentiment analysis
- **matplotlib/seaborn:** Visualisations
- **pandas:** Data manipulation
- **ollama:** Local LLM

---

## Final Checklist Before Demo Day

- [ ] App runs without crashing (test 3+ times)
- [ ] Non-technical person can use it without instructions
- [ ] Concept is clearly explained (try on a friend!)
- [ ] Interactive elements work smoothly (sliders, buttons, inputs)
- [ ] Demo is planned (what will you show? in what order?)
- [ ] One design choice is explained (be ready to talk about it)
- [ ] Team is ready to answer 2 questions (think of likely questions)
- [ ] Code is clean and commented
- [ ] You're excited about the concept (your enthusiasm is contagious!)

---

## Closing Remarks

Over 10 modules, you've learned:
- Probability and statistics
- Classical machine learning
- Deep learning and neural networks
- Natural language processing (classical and deep)
- How to think like a data scientist

This hackathon is your chance to **synthesise everything and teach someone else.**

The best apps won't be technically flashy. They'll be clear, interactive, and fun. They'll make people say: "Oh! I finally understand that concept."

Build with that goal in mind. You've got this. Let's make some people's ML journeys click!

---

## Example Team Brainstorm (Day 1 Morning)

**Team: "The Explainers"**

**Concept:** Word embeddings (from 3.10)

**Why?** "We all found embeddings confusing at first. But when we saw 'king' - 'man' + 'woman' ≈ 'queen', it clicked. Let's let others experience that moment."

**App idea:** 
- User types a word ("engineer")
- Find similar words in the embedding space
- Show why they're similar (both refer to people who build things)
- Let user do arithmetic ("engineer" - "male" + "female" → "engineer")
- Visualise in 2D (t-SNE projection)

**Technology:** Streamlit + pre-trained embeddings (Hugging Face)

**Demo plan:**
- Show "king" → similar words appear
- User asks: "Why is 'queen' similar to 'king'?"
- Do "king" - "man" + "woman" in real-time
- Show 2D plot of semantic space
- "See? The model learned that gender is one dimension of meaning!"

**One design choice to explain:** "We used a 2D projection so people could actually see the vector space visually. Most ML tools hide this. We wanted it visual so it clicks."

This is a good hackathon entry. It teaches, it's interactive, it's creative.

**Now you build yours!**
