import os
from dotenv import load_dotenv
load_dotenv()

from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from langchain_core.documents import Document

from langchain_chroma import Chroma

from langchain.chat_models import init_chat_model 

from langchain_core.runnables import RunnableParallel , RunnableLambda
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser 

api_key = os.getenv("GROQ_API_KEY")



## Setting up the Semantic Chunking with Threshold class
class ThresholdSemanticChunker :
    #Constructor
    def __init__(self , model_name ="all-MiniLM-L6-v2" , threshold = 0.7):
        self.model = SentenceTransformer(model_name)
        self.threshold = threshold
    
    #logic for semantic chunker 
    def split(self , text : str):
        sentences = [t.strip() for t in text.split("\n") if t.strip() ]
        embeddings = self.model.encode(sentences)

        chunks = []
        current_chunk = [sentences[0]]

        for i in range(1,len(sentences)):
            sim = cosine_similarity(
                [embeddings[i-1]] , [embeddings[i]]
            )[0][0]

            if sim >= self.threshold :
                current_chunk.append(sentences[i])
            
            else:
                chunks.append(" ".join(current_chunk) + ".")
                current_chunk = [sentences[i]]

        chunks.append(" ".join(current_chunk))

        return chunks
    

    def split_docs(self , docs):
        result =[]
        for doc in docs :
            for chunk in self.split(doc.page_content):
                result.append(Document(page_content = chunk , metadata = doc.metadata ))

        return result 



sample_text = """
LangChain is a framework for building applications with LLMs.
Langchain provides modular abstractions to combine LLMs with tools like OpenAI and Pinecone
You can create chains, agents, memory, and retrievers.
The Eiffel Tower is located in Paris.
France is a popular tourist destination. 
"""

doc = Document(page_content = sample_text , metadata = {
    "source" : "sample_text",
})
print(doc)


chunker = ThresholdSemanticChunker()
chunks = chunker.split_docs([doc])
print(chunks)



    
