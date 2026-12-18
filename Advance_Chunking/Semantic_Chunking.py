
"""
SEMANTIC CHUNKING 

SemanticChunker is a document splitter that uses embedding similarity between sentences to decide chunk boundaries.

It ensures that each chunk is semantically coherent and not cut off mid-thought like traditional character/token splitters.

"""

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np 


# Initilize the EMBEDDING Model
model = SentenceTransformer("all-MiniLM-L6-v2")

text = """
LangChain is a framework for building applications with LLMs.
Langchain provides modular abstractions to combine LLMs with tools like OpenAI and Pinecone .
You can create chains, agents, memory, and retrievers.
The Eiffel Tower is located in Paris.
France is a popular tourist destination.
"""

#Step 1 : Split the document into Sentences 
# \n : to split across NEW LINE 
# . : t split across Full Stop 
sentences = [s.strip() for s in text.split(".") if s.strip() ]
print(sentences)

#Step2: convert into embeddings
embeddings = model.encode(sentences)
print(embeddings)

#Step3 : Defining the threshold
threshold = 0.75
chunks = []
current_chunk = [sentences[0]]
print(current_chunk)

#step4 : semantic grouping based on the threshold
for i in range(1 , len(sentences)):
    sim = cosine_similarity(
        [embeddings[i-1]] , [embeddings[i] ]
    )[0][0]

    if sim >= threshold :
        current_chunk.append(sentences[i])
    else:
        chunks.append(" ".join(current_chunk))
        current_chunk = [sentences[i]]

#Append the last chunk 
chunks.append(" ".join(current_chunk))

#Output of the chunks
print("\n Semantic Chunks")
for idx , chunk in enumerate(chunks):
    print(f"\nChunk {idx+1}: \n{chunk}")
    

