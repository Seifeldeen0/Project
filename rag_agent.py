"""
rag_agent.py
------------
Retrieval-Augmented Generation (RAG) Q&A AI Agent.
Pipeline:
  1. Retrieve: TF-IDF + Cosine Similarity finds the most relevant FAQ records.
  2. Augment: Combines user query, retrieved FAQ context, and short chat memory.
  3. Generate: Uses Gemini API (if GEMINI_API_KEY is set) or an extractive fallback.
"""

import os
from typing import List, Dict, Any
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from google import genai
except ImportError:
    genai = None

GREETINGS = {"hi", "hello", "hey", "good morning", "good afternoon", "good evening"}
THANKS = {"thanks", "thank you", "thx", "appreciate it"}


class CustomerSupportRAGAgent:
    """A RAG-based Q&A Agent grounded in a customer support FAQ dataset."""

    def __init__(
        self,
        df: pd.DataFrame,
        top_k: int = 3,
        min_score: float = 0.12,
        model_name: str = "gemini-3.5-flash-lite",
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.top_k = top_k
        self.min_score = min_score
        self.model_name = model_name
        self.history: List[Dict[str, str]] = []

        # Combine question + answer into a searchable knowledge document
        self.documents = (
            "Question: " + self.df["question"].astype(str)
            + "\nAnswer: " + self.df["answer"].astype(str)
        ).tolist()

        # Build TF-IDF index
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.doc_matrix = self.vectorizer.fit_transform(self.documents)

        # Optional Gemini LLM client
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.client = genai.Client(api_key=self.api_key) if (genai and self.api_key) else None

    def retrieve(self, query: str) -> List[Dict[str, Any]]:
        """Retrieve the top-k most relevant FAQ entries for a given user query."""
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.doc_matrix).flatten()
        top_indices = scores.argsort()[::-1][: self.top_k]

        results = []
        for idx in top_indices:
            score = float(scores[idx])
            if score >= self.min_score:
                results.append(
                    {
                        "index": int(idx),
                        "question": str(self.df.loc[idx, "question"]),
                        "answer": str(self.df.loc[idx, "answer"]),
                        "score": round(score, 4),
                    }
                )
        return results

    def _build_prompt(self, query: str, retrieved_docs: List[Dict[str, Any]]) -> str:
        """Build an augmented prompt containing retrieved FAQ context and recent history."""
        if retrieved_docs:
            context_blocks = [
                f"[FAQ #{i + 1} | relevance={doc['score']}]\nQ: {doc['question']}\nA: {doc['answer']}"
                for i, doc in enumerate(retrieved_docs)
            ]
            context_text = "\n\n".join(context_blocks)
        else:
            context_text = "No matching FAQ entries were found."

        recent_history = self.history[-4:]
        history_text = "\n".join(
            f"{turn['role'].capitalize()}: {turn['content']}" for turn in recent_history
        ) or "None"

        return (
            "You are a friendly, helpful Customer Support AI Agent.\n"
            "- If the user greets you or makes casual small talk (e.g., 'hi', 'hello', 'how are you', 'thanks'), "
            "respond naturally and warmly and ask how you can help today—never say you lack information for greetings.\n"
            "- For actual customer support questions, answer using ONLY the retrieved FAQ context below. "
            "If the context does not contain the answer, politely say you do not have that information and suggest contacting support.\n\n"
            f"### Recent Conversation\n{history_text}\n\n"
            f"### Retrieved FAQ Context\n{context_text}\n\n"
            f"### User Message\n{query}\n\n"
            "### Response"
        )

    def ask(self, query: str) -> Dict[str, Any]:
        """Run the full Retrieve -> Augment -> Generate pipeline for a user query."""
        clean = query.strip().lower().rstrip("!?.,")
        retrieved_docs = [] if (clean in GREETINGS or clean in THANKS) else self.retrieve(query)

        if self.client is not None:
            prompt = self._build_prompt(query, retrieved_docs)
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
            )
            answer_text = response.text.strip()
            mode = "gemini-rag"
        else:
            # Extractive fallback when GEMINI_API_KEY is not configured
            if clean in GREETINGS:
                answer_text = "Hello! How can I help you today?"
            elif clean in THANKS:
                answer_text = "You're welcome! Let me know if there's anything else I can help with."
            elif retrieved_docs:
                answer_text = retrieved_docs[0]["answer"]
            else:
                answer_text = (
                    "I couldn't find an exact match in the FAQ knowledge base. "
                    "Please rephrase your question or contact customer support."
                )
            mode = "retrieval-only"

        self.history.append({"role": "user", "content": query})
        self.history.append({"role": "assistant", "content": answer_text})

        return {
            "query": query,
            "answer": answer_text,
            "sources": retrieved_docs,
            "mode": mode,
        }