import os
import faiss
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

# -----------------------------
# Load environment variables
# -----------------------------
load_dotenv()

# -----------------------------
# Initialize OpenAI client (GLOBAL)
# -----------------------------
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# -----------------------------
# Setup paths
# -----------------------------
BASE_PATH = r"C:\Users\nikhi\OneDrive\Desktop\medical-chatbot\data"
FAISS_INDEX_FILE = os.path.join(BASE_PATH, "medquad_faiss.index")
METADATA_FILE = os.path.join(BASE_PATH, "medquad_metadata.pkl")

# -----------------------------
# Load FAISS + metadata (GLOBAL & SAFE)
# -----------------------------
def load_faiss_and_metadata():
    index = faiss.read_index(FAISS_INDEX_FILE)
    df = pd.read_pickle(METADATA_FILE)
    return index, df

index, df = load_faiss_and_metadata()

print(f"✅ Loaded FAISS index with {index.ntotal} vectors")
print(f"✅ Loaded metadata with {len(df)} rows")

# -----------------------------
# Follow-up question detection
# -----------------------------
def needs_clarification(query: str) -> bool:
    query_lower = query.lower()

    # 1. If it's a clear informational question → NO clarification
    info_triggers = [
        "what is", "what are", "symptoms of",
        "treatment", "causes of", "definition",
        "meaning", "types of"
    ]

    if any(trigger in query_lower for trigger in info_triggers):
        return False

    # 2. Symptom-like vague statements → NEED clarification
    vague_symptoms = [
        "pain", "ache", "hurt", "discomfort",
        "not feeling well", "sick", "problem"
    ]

    # Very short symptom statements
    if len(query_lower.split()) <= 3:
        return True

    return any(symptom in query_lower for symptom in vague_symptoms)



def get_followup_question(query: str) -> str:
    return (
        "Could you please provide more details? For example:\n"
        "- How long have you had this symptom?\n"
        "- Is it mild, moderate, or severe?\n"
        "- Are there any other symptoms?"
    )


# -----------------------------
# Keyword-based retrieval
# -----------------------------
def keyword_search(query: str, df: pd.DataFrame, top_n: int = 5):
    """
    Simple keyword matching over metadata contexts.
    Returns list of contexts.
    """
    query_terms = set(query.lower().split())

    scored = []
    for _, row in df.iterrows():
        text = row["context"].lower()
        match_count = sum(1 for term in query_terms if term in text)
        if match_count > 0:
            scored.append((match_count, row["context"]))

    # Sort by number of matched terms (descending)
    scored.sort(key=lambda x: x[0], reverse=True)

    # Return top-N contexts
    return [context for _, context in scored[:top_n]]


# -----------------------------
# Merge semantic + keyword contexts
# -----------------------------
def merge_contexts(semantic_contexts, keyword_contexts, max_contexts=8):
    """
    Merge and deduplicate contexts while preserving order.
    """
    merged = []
    seen = set()

    for ctx in semantic_contexts + keyword_contexts:
        if ctx not in seen:
            merged.append(ctx)
            seen.add(ctx)
        if len(merged) >= max_contexts:
            break

    return merged



# -----------------------------
# Retrieval + Generation
# -----------------------------
def get_answer(query: str, k: int = 5) -> str:
    """
    Retrieve top-k documents from FAISS and generate answer with GPT.
    Uses hybrid semantic + keyword retrieval.
    """

    # -----------------------------
    # FOLLOW-UP QUESTION CHECK
    # -----------------------------
    if needs_clarification(query):
        return get_followup_question(query)

    # 1. Embed the query
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=query
    )

    query_vector = np.array(
        response.data[0].embedding, dtype="float32"
    ).reshape(1, -1)

    # 2. Semantic search (FAISS)
    distances, indices = index.search(query_vector, k)

    # -----------------------------
    # 3. Semantic retrieval contexts (DEFINE FIRST ✅)
    # -----------------------------
    semantic_contexts = [
        df.iloc[idx]["context"]
        for idx in indices[0]
        if idx != -1
    ]

    # -----------------------------
    # 4. Keyword retrieval contexts
    # -----------------------------
    keyword_contexts = keyword_search(query, df, top_n=5)

    # -----------------------------
    # 5. Merge semantic + keyword
    # -----------------------------
    retrieved_contexts = merge_contexts(
        semantic_contexts,
        keyword_contexts,
        max_contexts=8
    )

    if not retrieved_contexts:
        return "I don't know."

    context_text = "\n\n".join(retrieved_contexts)

    # 6. Build prompt
    prompt = f"""
    You are a medical information assistant.
    Answer the question using only the provided context.
    If the answer is not in the context, say "I don’t know".

    Question: {query}

    Context:
    {context_text}
    """

    # 7. Call GPT
    chat_response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    return chat_response.choices[0].message.content.strip()
