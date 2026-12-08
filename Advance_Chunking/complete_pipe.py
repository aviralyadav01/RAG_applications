# COMPLETE RAG PIPELINE WITH SEMANTIC CHUNKING

import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
