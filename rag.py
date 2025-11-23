import chromadb
import ollama


def chunk(text, size=500):
    return [text[i:i+size] for i in range(0, len(text), size)]

client = chromadb.Client()
collection = client.get_or_create_collection("docs")

with open("data/docs.txt", "r", encoding="utf-8") as f:
    text = f.read()

chunks = chunk(text)

def embed(texts):
    return [
        ollama.embeddings(model="llama3.2:1b", prompt=t)["embedding"]
        for t in texts
    ]

embs = embed(chunks)

collection.add(
    ids=[str(i) for i in range(len(chunks))],
    documents=chunks,
    embeddings=embs
)

print("Documents added to the collection.")


def ask(query):
    q_emb = embed([query])[0]

    result = collection.query(
        query_embeddings=[q_emb],
        n_results=3
    )

    context = "\n\n".join(result["documents"][0])

    prompt = f"Use only the following context to answer the question.\n\nContext:\n{context}\n\nQuestion: {query}"

    answer = ollama.chat(
        model="llama3.2:1b",
        messages=[{"role": "user", "content": prompt}]
    )

    print("\nAnswer:\n")
    print(answer["message"]["content"])

ask("Explain the main idea of the document.")
