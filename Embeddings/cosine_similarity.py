import numpy as np 

def cosine_similarity(vec1 , vec2):
    """
    if similarity score 1 = very similar
    0 = not related
    -1 = very oppostie
    """
    dot_product = np.dot(vec1 , vec2)
    norm_a = np.linalg.norm(vec1)
    norm_b = np.linalg.norm(vec2)

    similarity_score = dot_product / (norm_a * norm_b)
    return similarity_score 


cat = [ 0.2 , 0.3 , 0.5]
kitten = [0.2 , 0.4 , 0.3]
cat_kitten_simi = cosine_similarity(cat , kitten)
print(cat_kitten_simi)
