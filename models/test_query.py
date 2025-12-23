from retriever import get_answer

question = "How is pneumonia treated?"
answer = get_answer(question, k=5)

print("❓ Question:", question)
print("💡 Answer:", answer)
