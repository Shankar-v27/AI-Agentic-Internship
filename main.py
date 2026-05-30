

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

# Set this to True to avoid downloading large transformer models and use a lightweight TF-IDF fallback.
USE_TFIDF_FALLBACK = True

try:
	if not USE_TFIDF_FALLBACK:
		from sentence_transformers import SentenceTransformer
	else:
		# avoid importing heavy model when using fallback
		SentenceTransformer = None
except Exception:
	SentenceTransformer = None

document = """
Artificial Intelligence (AI) is one of the fastest-growing fields in modern technology, influencing industries such as healthcare, education, finance, transportation, and entertainment. 
AI systems are designed to simulate human intelligence by performing tasks like problem-solving, decision-making, speech recognition, and visual perception. 
Machine Learning (ML), a major branch of AI, enables computers to learn patterns from data and make predictions or decisions without explicit programming. 
Deep Learning, a subset of machine learning, uses artificial neural networks with multiple layers to process large amounts of data and achieve high accuracy in tasks such as image recognition, natural language understanding, and autonomous driving.

Natural Language Processing (NLP) is another important area of AI that focuses on enabling computers to understand, interpret, and generate human language. 
NLP applications include chatbots, sentiment analysis, machine translation, question-answering systems, and virtual assistants like Siri, Alexa, and Google Assistant. 
Large Language Models (LLMs) are advanced NLP systems trained on massive datasets to generate human-like text, answer questions, summarize content, and assist users in various tasks. 
These models rely heavily on transformer architectures, which use attention mechanisms to process contextual relationships between words in a sentence.

Retrieval-Augmented Generation (RAG) is an advanced AI framework that combines information retrieval with generative language models to improve response accuracy and contextual relevance. 
Instead of relying only on pre-trained knowledge, a RAG system retrieves relevant information from external sources such as documents, PDFs, databases, or vector stores before generating a response. 
This approach reduces hallucination and ensures that the generated answers are based on factual and domain-specific information. 
RAG systems are widely used in customer support, enterprise search systems, legal document analysis, medical knowledge assistants, and educational platforms.

Vector databases play a critical role in modern RAG architectures. 
A vector database stores embeddings, which are numerical representations of text, images, or other forms of data generated using embedding models. 
These embeddings capture semantic meaning, allowing the system to perform similarity searches efficiently. 
Popular vector databases include FAISS, Pinecone, ChromaDB, Weaviate, and Milvus. 
When a user submits a query, the query is converted into an embedding vector and compared with stored vectors to retrieve the most relevant information. 
The retrieved context is then provided to the language model to generate accurate and meaningful responses.

Embeddings are generated using transformer-based models such as Sentence Transformers, OpenAI embedding models, or Hugging Face models. 
These embeddings represent text in high-dimensional vector space, where semantically similar texts are positioned closer together. 
Cosine similarity, Euclidean distance, and dot product are commonly used techniques to measure similarity between vectors. 
Efficient vector indexing methods such as HNSW and IVF help optimize retrieval speed and scalability in large-scale applications.

Cloud computing has further accelerated the adoption of AI and RAG systems. 
Platforms like Google Colab, AWS, Microsoft Azure, and Google Cloud Platform provide scalable infrastructure for training and deploying machine learning models. 
Google Colab is especially popular among students and researchers because it offers free GPU access and an easy-to-use notebook environment for experimentation. 
Developers commonly use Python libraries such as LangChain, Transformers, SentenceTransformers, and FAISS to build end-to-end RAG pipelines.

AI ethics and responsible AI development are becoming increasingly important as AI adoption grows worldwide. 
Key concerns include data privacy, bias in machine learning models, misinformation, transparency, and accountability. 
Researchers and organizations are working to create fair, explainable, and secure AI systems that benefit society while minimizing risks. 
Governments and international organizations are also introducing regulations and frameworks to ensure responsible AI deployment across industries.

The future of AI is expected to bring significant advancements in robotics, healthcare diagnostics, personalized education, autonomous systems, and scientific research. 
As AI models continue to improve, integrating retrieval systems, vector databases, and real-time knowledge sources will become essential for building intelligent and trustworthy applications. 
Retrieval-Augmented Generation represents a major step toward creating AI systems that are more reliable, context-aware, and capable of delivering accurate information in real-world scenarios.

"""

chunks = document.split(".")
chunks = [chunk.strip() for chunk in chunks if chunk.strip()]


query = input("Enter your question: ")

if SentenceTransformer is not None and not USE_TFIDF_FALLBACK:
	try:
		model = SentenceTransformer('all-MiniLM-L6-v2')
		embeddings = model.encode(chunks)
		query_embedding = model.encode(query)
	except Exception as e:
		print("Warning: failed to load transformer model, switching to TF-IDF fallback.", e)
		SentenceTransformer = None

if SentenceTransformer is None or USE_TFIDF_FALLBACK:
	vectorizer = TfidfVectorizer()
	embeddings = vectorizer.fit_transform(chunks).toarray()
	query_embedding = vectorizer.transform([query]).toarray()[0]

similarities = cosine_similarity([query_embedding], embeddings)

best_match_index = similarities.argmax()

retrieved_chunk = chunks[best_match_index]

prompt = f"""
Context:
{retrieved_chunk}

Question:
{query}
"""

print("\nUSER QUERY:\n")
print(query)

print("\nMOST RELEVANT CHUNK:\n")
print(retrieved_chunk)

print("\nAUGMENTED PROMPT:\n")
print(prompt)

print("\nSIMULATED LLM RESPONSE:\n")
print(f"Based on the retrieved context, {retrieved_chunk}.")