
documents = [
    "Artificial Intelligence is the ability of machines to perform tasks that normally require human intelligence.",

    "Machine Learning is a subset of Artificial Intelligence that allows computers to learn patterns from data.",

    "Deep Learning is a subset of Machine Learning that uses neural networks with multiple layers.",

    "Natural Language Processing enables computers to understand and process human language.",

    "Retrieval Augmented Generation combines information retrieval with generative AI to produce context-aware answers.",

    "Vector databases store numerical representations of data called embeddings and support similarity search.",

    "Python is a popular programming language used in Artificial Intelligence and Machine Learning."
]

if __name__ == "__main__":
    print("Our Knowledge Base:")
    for i, document in enumerate(documents, start=1):
        print(f"{i}. {document}")
