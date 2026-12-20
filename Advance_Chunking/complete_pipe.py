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
The Marathas are a group of people native to the Deccan Plateau, particularly present-day Maharashtra. They are identified by the Marathi language, which has a rich and continuous literary history dating back to the 12th century. During the 13th century, most of Maharashtra was ruled by the Yadava dynasty, whose capital was Devagiri (present-day Daulatabad). In the early 14th century, the Yadava dynasty was defeated by the Khilji Sultanate of Delhi. Despite these political changes, cultural traditions continued to flourish, particularly those associated with Bhakti (devotion to the divine or a particular deity). Between the 7th and 17th centuries, saints and spiritual seekers from different parts of India followed the path of Bhakti rather than focusing solely on external rituals. These saints belonged to diverse sections of society and composed devotional songs and poetry in the languages spoken by ordinary people, helping their messages spread widely.
Later, Mughal nobleman Shaista Khan invaded Chhatrapati Shivaji's territories with a large army and continued his attacks for three years. Eventually, Chhatrapati Shivaji, accompanied by only a few soldiers, launched a daring night raid on Shaista Khan's camp. Shaista Khan barely escaped, losing a few fingers, and soon left Maharashtra. In retaliation for the prolonged attacks, Chhatrapati Shivaji sacked Surat, a wealthy port city of the Mughal Empire in present-day Gujarat, and acquired an enormous treasure worth nearly one crore rupees, a huge amount at that time. However, he avoided attacking religious places and spared the house of Mohandas Parekh, a charitable man. He raided Surat once again a few years later. These events became widely known and were even reported in the London Gazette, which mentioned that Chhatrapati Shivaji had written to European diplomatic agents in Surat demanding immediate monetary presents and threatening to return and ruin the city if they failed to comply. The sacking of Surat greatly damaged the prestige and reputation of the Mughal Empire. In response, Aurangzeb sent the distinguished Rajput general Jai Singh to defeat Chhatrapati Shivaji. Facing Jai Singh's forces, Chhatrapati Shivaji had to accept defeat at Purandar Fort, near Pune, and sign a treaty. Under the agreement, he surrendered a considerable portion of his kingdom, and his son Sambhaji had to enter Mughal service.
"""

doc = Document(page_content = sample_text , metadata = {
    "source" : "sample_text",
})
print(doc)


chunker = ThresholdSemanticChunker()
chunks = chunker.split_docs([doc])
print(chunks)

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Setting the vector database
vectorstore = Chroma.from_documents(chunks , embedding)
retriever = vectorstore.as_retriever()


# Prompt Template
template = """Answer the question based on the following context :

{context}

Question : {question}
"""

prompt = PromptTemplate.from_template(template)

## setting up the LLM model

llm = init_chat_model(model = "groq:openai/gpt-oss-120b" , temperature = 0.4)

# LCEL Chain With Retriever 
rag_chain =(
    RunnableParallel(
        {
            'context' : lambda x: retriever.invoke(x["question"]),
            'question' : lambda x : x['question']
        }
    )
    | prompt
    | llm
    | StrOutputParser()
)

query = {'question' : " Why did Chhatrapati Shivaji attack Surat, and what was the impact of this attack on the Mughal Empire?"}
result = rag_chain.invoke(query)

print(result)


