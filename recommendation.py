# recommendation.py

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# ---------- LOAD DATA ----------
sales = pd.read_csv("E-commerece sales data 2024.csv")
products = pd.read_csv("product_details.csv")
customers = pd.read_csv("customer_details.csv")

# ---------- CLEAN COLUMN NAMES ----------
def clean_columns(df):
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    return df

sales = clean_columns(sales)
products = clean_columns(products)
customers = clean_columns(customers)

# ---------- AUTO FIX COLUMN NAMES ----------
for col in sales.columns:
    if 'user' in col:
        sales = sales.rename(columns={col: 'user_id'})
    elif 'product' in col:
        sales = sales.rename(columns={col: 'product_id'})
    elif 'interaction' in col:
        sales = sales.rename(columns={col: 'interaction'})

for col in products.columns:
    if 'product' in col:
        products = products.rename(columns={col: 'product_id'})
        break

for col in customers.columns:
    if 'user' in col or 'customer' in col:
        customers = customers.rename(columns={col: 'user_id'})
        break

# ---------- FIX ID FORMAT ----------
sales['product_id'] = sales['product_id'].astype(str).str.replace(r'\D', '', regex=True)
products['product_id'] = products['product_id'].astype(str).str.replace(r'\D', '', regex=True)

sales['user_id'] = sales['user_id'].astype(str).str.replace(r'\D', '', regex=True)
customers['user_id'] = customers['user_id'].astype(str).str.replace(r'\D', '', regex=True)

# ---------- FIX INTERACTION ----------
sales['interaction'] = sales['interaction'].astype(str).str.lower().str.strip()

interaction_map = {
    'view': 1,
    'cart': 2,
    'purchase': 3
}

sales['rating'] = sales['interaction'].map(interaction_map)

# ---------- CLEAN ----------
sales = sales.dropna(subset=['user_id', 'product_id', 'rating'])

# ---------- MERGE ----------
data = pd.merge(sales, products, on='product_id', how='inner')
data = pd.merge(data, customers, on='user_id', how='inner')

print("Data after merge:", data.shape)

# ---------- FALLBACK ----------
if data.empty:
    print("⚠️ Merge failed → using sales dataset only")
    data = sales.copy()

# ---------- USER-ITEM MATRIX ----------
user_item_matrix = data.pivot_table(
    index='user_id',
    columns='product_id',
    values='rating',
    aggfunc='mean'
).fillna(0)

print("Matrix shape:", user_item_matrix.shape)

if user_item_matrix.shape[0] == 0:
    print("❌ ERROR: No data available")
    exit()

# ---------- SIMILARITY ----------
user_similarity = cosine_similarity(user_item_matrix)

# ---------- RECOMMEND FUNCTION ----------
def recommend(user_id, n=5):
    if user_id not in user_item_matrix.index:
        return []

    user_idx = user_item_matrix.index.get_loc(user_id)
    scores = user_similarity[user_idx]

    similar_users = np.argsort(scores)[::-1][1:]

    recommended = set()

    for u in similar_users:
        items = user_item_matrix.iloc[u]
        recommended.update(items[items > 0].index)

        if len(recommended) >= n:
            break

    return list(recommended)[:n]

# ---------- PRODUCT NAME FUNCTION ----------
def get_product_names(product_ids):
    if 'product_name' in products.columns:
        return products[products['product_id'].isin(product_ids)]['product_name'].tolist()
    else:
        return product_ids

# ---------- TEST ----------
user_id = user_item_matrix.index[0]

recommended_ids = recommend(user_id)

print("\nRecommended Product IDs:")
print(recommended_ids)

print("\nRecommended Products:")
print(get_product_names(recommended_ids))



print("Common product IDs:",
      set(sales['product_id']).intersection(set(products['product_id'])))

print("Common user IDs:",
      set(sales['user_id']).intersection(set(customers['user_id'])))