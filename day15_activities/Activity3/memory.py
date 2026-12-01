
import chromadb
from sentence_transformers import SentenceTransformer


# Local embedding model

model = SentenceTransformer("all-MiniLM-L6-v2")

# ChromaDB storage
client = chromadb.PersistentClient(path="./memory_db")

collection = client.get_or_create_collection(
    name="agent_memory"
)


class Memory:

    def __init__(self, max_turns=4):
        self.max_turns = max_turns
        self.history = []
        self.summary = ""

    # Save a completed conversation turn
    def add_turn(self, question, answer):

        turn = {
            "question": question,
            "answer": answer
        }

        self.history.append(turn)

        # Save conversation in long-term memory
        text = f"User: {question}\nAssistant: {answer}"

        embedding = model.encode(text).tolist()

        collection.add(
            ids=[f"turn_{collection.count()}"],
            documents=[text],
            embeddings=[embedding]
        )

        # Keep only recent turns
        if len(self.history) > self.max_turns:
            old_turn = self.history.pop(0)

            self.summary += (
                old_turn["question"] + " "
                + old_turn["answer"] + " "
            )
            self.summary = self.summary[-1000:]

    # Retrieve important information
    def search_memory(self, question):

        embedding = model.encode(question).tolist()

        results = collection.query(
            query_embeddings=[embedding],
            n_results=3
        )

        if results["documents"]:
            return results["documents"][0]

        return []

    # Get complete memory context
    def get_context(self, question):

        old_memory = self.search_memory(question)

        recent = "\n".join(
            f"User: {turn['question']}\n"
            f"Assistant: {turn['answer']}"
            for turn in self.history
        )

        return f"""
Previous conversation summary:
{self.summary}

Relevant long-term memories:
{old_memory}

Recent conversation:
{recent}
"""