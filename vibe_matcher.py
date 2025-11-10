## Hi my name is Abhishek Bhatt and I would like to say
##AI is a rapidly growing technology and we all should use this opportunity to grow.
##I would like to join the team as i am very enthusiastic in learning about AI
## it would be great if you let an enthusiastic person join the team
 

import pandas as pd
import numpy as np

products = [
    {"name": "Boho Dress", "desc": "Flowy, earthy tones for festival vibes", "tags": ["boho", "flowy", "festival"]},
    {"name": "Denim Jacket", "desc": "Classic blue denim with a modern fit", "tags": ["casual", "retro", "cool"]},
    {"name": "Cozy Knit Sweater", "desc": "Soft and warm for chilly evenings", "tags": ["cozy", "warm", "winter"]},
    {"name": "Silk Scarf", "desc": "Elegant accessory with floral patterns", "tags": ["elegant", "floral", "vintage"]},
    {"name": "Athletic Sneakers", "desc": "Lightweight and comfortable for daily runs", "tags": ["sporty", "active", "minimal"]},
    {"name": "Leather Tote Bag", "desc": "Spacious and stylish, perfect for work", "tags": ["chic", "work", "practical"]},
    {"name": "Graphic Tee", "desc": "Soft cotton T-shirt with retro print", "tags": ["casual", "retro", "streetwear"]},
    {"name": "Linen Pants", "desc": "Breathable fabric ideal for summer days", "tags": ["minimal", "boho", "casual"]},
    {"name": "Puffer Jacket", "desc": "Insulated jacket for cold-weather comfort", "tags": ["winter", "outdoor", "cozy"]},
    {"name": "Maxi Skirt", "desc": "Elegant full-length skirt with floral patterns", "tags": ["boho", "feminine", "flowy"]}
]

data = pd.DataFrame(products)

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.metrics.pairwise import cosine_similarity

vectorizer = TfidfVectorizer()

embeddings = vectorizer.fit_transform(data["desc"])

query = "elegant jacket"

query_emb = vectorizer.transform([query]) 

similarities = cosine_similarity(query_emb, embeddings).flatten()

top_idx = np.argsort(similarities)[::-1]

for i in top_idx[:3]:
    print(f"{data['desc'][i]} — Similarity: {similarities[i]:.3f}")