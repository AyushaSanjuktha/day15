from memory import Memory

memory = Memory(max_turns=4)

# First conversation: important fact
memory.add_turn(
    "My project name is RapidCare.",
    "I will remember that your project is RapidCare."
)

# Add 15 filler conversations
for i in range(1, 16):
    memory.add_turn(
        f"Tell me something about topic {i}.",
        f"This is a filler response about topic {i}."
    )

# Ask about the original fact
question = "What is my project name?"

print("\n========== MEMORY TEST ==========")

print("\nRecent turns:", len(memory.history))

print("\nShort-term summary:")
print(memory.summary)

print("\nLong-term memory search:")
results = memory.search_memory(question)

for result in results:
    print(result)

print("\nFinal memory context:")
print(memory.get_context(question))