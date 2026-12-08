# Customer Support RAG Q&A AI Agent

An AI course project implementing a **Retrieval-Augmented Generation (RAG) Q&A Agent** grounded in a real customer support FAQ dataset from **Hugging Face**.

---

## 1. Dataset
- **Name:** `MakTek/Customer_support_faqs_dataset`
- **Source:** [Hugging Face — Customer Support FAQs Dataset](https://huggingface.co/datasets/MakTek/Customer_support_faqs_dataset)
- **Description:** Contains 200 structured Frequently Asked Questions (FAQs) and answers covering account management, payment methods, order tracking, shipping, and returns. Each record has two fields: `question` and `answer`.

---

## 2. How the AI Agent Works (RAG Architecture)
Every user query goes through a 3-stage pipeline:
1. **Retrieve:** Converts all FAQ entries into numerical vectors using **TF-IDF**, then computes **Cosine Similarity** to retrieve the top 3 most relevant FAQ records.
2. **Augment:** Combines the user's question, the retrieved FAQ context, and recent conversation history (memory) into a structured prompt.
3. **Generate:**
   - **With `GEMINI_API_KEY`:** Sends the augmented prompt to `gemini-2.5-flash` to generate a natural, grounded response strictly from the retrieved context.
   - **Without an API key:** Automatically runs in **Retrieval-Only Fallback** mode and returns the best-matching FAQ answer along with its similarity score.

---

## 3. Project Structure
- `load_data.py` — Downloads the dataset from Hugging Face and caches a clean local copy as `customer_support_faqs.csv`.
- `rag_agent.py` — Implements `CustomerSupportRAGAgent` (TF-IDF indexing, cosine-similarity retrieval, short-term conversation memory, and Gemini/fallback generation).
- `main.py` — Interactive CLI chat interface with a built-in `--demo` mode.
- `requirements.txt` — Python dependencies (`datasets`, `pandas`, `scikit-learn`, `google-genai`).

---

## 4. Setup & Running

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: (Optional) Set Your Gemini API Key
To enable full LLM generation (you can get a free key from Google AI Studio):
- **Windows (CMD):**
  ```cmd
  set GEMINI_API_KEY=your_api_key_here
  ```
- **macOS / Linux:**
  ```bash
  export GEMINI_API_KEY="your_api_key_here"
  ```

### Step 3: Run the Agent
- **Interactive chat mode:**
  ```bash
  python main.py
  ```
- **Quick demo mode (runs 3 sample questions):**
  ```bash
  python main.py --demo
  ```

---

## 5. Key Talking Points for Your Presentation
- **Why RAG instead of Fine-Tuning?** RAG is faster, requires no GPU training, lets you update the knowledge base simply by updating the CSV file, and reduces hallucinations by grounding answers in retrieved sources.
- **How is retrieval quality measured?** Using **TF-IDF** vectorization with **Cosine Similarity** and a minimum relevance threshold (`min_score = 0.12`) to filter out unrelated matches.
