import os

os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'

import pandas as pd
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Show all columns regardless of how many there are
pd.set_option('display.max_columns', None)

# Show the full text inside each cell (no more "...")
pd.set_option('display.max_colwidth', None)

# Load News
news = pd.read_csv('MINDsmall_dev/news.tsv', sep='\t', names=['news_id', 'cat', 'subcat', 'title', 'abs', 'url', 'ent', 'rel'])

# Load Behaviors
# Load Behaviors
behaviours = pd.read_csv('MINDsmall_dev/behaviors.tsv', sep='\t', names=['imp_id', 'user_id', 'time', 'history', 'impressions'])

behaviours['history'] = behaviours['history'].fillna('')

# Single Explosion logic
behaviours['impressions'] = behaviours['impressions'].str.split()
behaviours = behaviours.explode('impressions')

# Split and clean
behaviours[['article_id', 'clicked']] = behaviours['impressions'].str.split('-', expand=True)
behaviours['clicked'] = behaviours['clicked'].astype(int)

print(behaviours[['user_id', 'article_id', 'clicked']].head(10))

news.to_csv('news.csv', index=False)
behaviours.to_csv('behaviors.csv', index=False)

model = SentenceTransformer('all-MiniLM-L6-v2')

titles = news['title'].tolist()

print("Computing embeddings for news titles...")

title_embeddings = model.encode(titles, show_progress_bar=True)

np.save('title_embeddings.npy', title_embeddings)
print("Embeddings saved to 'title_embeddings.npy'")

title_embeddings = np.load('title_embeddings.npy')

news_id_to_title_embedding = {

    news_id:  title_embeddings[idx] 
    for idx, news_id in enumerate(news['news_id'])
}
    
news_id_to_title_embedding[' '] = np.zeros(384)

def get_user_vector (history_str):
    if not history_str:
        return np.zeros(384)
    # Split the history string into a list of IDs
    article_ids = history_str.split()
    
    # Get the embedding for each ID (if it exists in our news set)
    vectors = [news_id_to_title_embedding[nid] for nid in article_ids if nid in news_id_to_title_embedding]

    if not vectors:
        return np.zeros(384)
    
    return np.mean(vectors, axis=0)

print("Creating user profiles...")
user_profiles = behaviours.groupby('user_id')['history'].first().apply(get_user_vector)

def calculate_similarity(user_vec, article_id):
    if article_id not in news_id_to_title_embedding:
        return 0.0

    article_vec = news_id_to_title_embedding[article_id].reshape(1, -1)
    user_vec = user_vec.reshape(1, -1)
    
    return cosine_similarity(user_vec, article_vec)[0][0]

print("Calculating similarities...")

# 1. Create a quick lookup for user profiles
# This maps user_id -> their 384-dim vector
user_dict = user_profiles.to_dict()

# 2. Define a function to get the score for one row
def get_score(row):
    u_vec = user_dict.get(row['user_id'])
    a_id = row['article_id']
    
    if u_vec is None or a_id not in news_id_to_title_embedding:
        return 0.0
    
    # Calculate similarity between User and Candidate Article
    a_vec = news_id_to_title_embedding[a_id].reshape(1, -1)
    u_vec = u_vec.reshape(1, -1)
    return cosine_similarity(u_vec, a_vec)[0][0]

print("Computing similarity scores for the training set...")
# We apply this to our exploded dataframe
behaviours['similarity'] = behaviours.apply(get_score, axis=1)

# Feature: Article Popularity
pop_map = behaviours['article_id'].value_counts().to_dict()
behaviours['article_popularity'] = behaviours['article_id'].map(pop_map)

# Feature: Category (Let's convert the text category into a number)
behaviours = behaviours.merge(news[['news_id', 'cat']], left_on='article_id', right_on='news_id', how='left')
behaviours['cat_code'] = behaviours['cat'].astype('category').cat.codes

# Drop the columns we don't need for math (like URLs or raw strings)
final_data = behaviours[['user_id', 'article_id', 'similarity', 'article_popularity', 'cat_code', 'clicked']]

final_data.to_csv('final_training_features.csv', index=False)
print("Project Phase 1 & 2 Complete! Feature matrix saved.")