import kagglehub
# dataset link : https://www.kaggle.com/datasets/lokeshparab/amazon-products-dataset/data
# Download latest version of the dataset
path = kagglehub.dataset_download("lokeshparab/amazon-products-dataset")

print("✅ Dataset downloaded successfully!")
print("📁 Path to dataset files:", path)

import os

for dirname, _, filenames in os.walk(path):
    for filename in filenames:
        print(os.path.join(dirname, filename))

import pandas as pd

file_path = os.path.join(path, "Amazon-Products.csv")
df = pd.read_csv(file_path)

print(df.shape)
display(df.head())
from pathlib import Path

DATASET_PATH = Path('/kaggle/input/amazon-products-dataset')
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import os
import warnings
warnings.filterwarnings('ignore')

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import kagglehub

# Download dataset and assign path globally
dataset_path = kagglehub.dataset_download("lokeshparab/amazon-products-dataset")
print(f"✅ Dataset downloaded to: {dataset_path}")
from pathlib import Path
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class ProductDatabase:
    def __init__(self, dataset_path: Path):
        self.dataset_path = dataset_path
        self.products_df = None
        self.embeddings = None
        self.embedding_model = None

    def load_all_csvs(self):
        all_dfs = []
        csv_files = list(Path(self.dataset_path).glob("*.csv"))
        print(f"Total CSV files found: {len(csv_files)}")

        for csv_file in csv_files:
            print(f"Trying to load: {csv_file.name}")
            try:
                df = pd.read_csv(csv_file, encoding='utf-8', on_bad_lines='skip')
                df.columns = df.columns.str.strip().str.lower()
                category = csv_file.stem
                df['category'] = category

                column_rename = {
                    'actual_price': 'price',
                    'ratings': 'rating',
                    'no_of_ratings': 'reviews'
                }
                df.rename(columns=column_rename, inplace=True)

                if 'brand' not in df.columns:
                    df['brand'] = "Unknown"

                needed_cols = ['name', 'price', 'rating', 'reviews', 'category', 'brand']
                avail = [c for c in needed_cols if c in df.columns]

                if 'name' in avail:
                    print(f"  Added {csv_file.name} with columns: {avail}")
                    all_dfs.append(df[avail])
                else:
                    print(f"  Skipped {csv_file.name}: 'name' column missing")
            except Exception as e:
                print(f"Error loading {csv_file.name}: {str(e)[:60]}")
                continue

        if not all_dfs:
            raise ValueError("No CSV files loaded with valid product data. Check dataset path or CSV formats.")

        combined = pd.concat(all_dfs, ignore_index=True)

        if 'brand' not in combined.columns:
            combined['brand'] = "Unknown"
        else:
            combined['brand'] = combined['brand'].fillna('Unknown')

        if 'price' not in combined.columns:
            combined['price'] = 0
        else:
            combined['price'] = pd.to_numeric(combined['price'], errors='coerce').fillna(0)

        if 'rating' not in combined.columns:
            combined['rating'] = 0
        else:
            combined['rating'] = pd.to_numeric(combined['rating'], errors='coerce').fillna(0)

        if 'reviews' not in combined.columns:
            combined['reviews'] = 0
        else:
            combined['reviews'] = pd.to_numeric(combined['reviews'], errors='coerce').fillna(0)

        combined = combined.drop_duplicates(subset=['name'])
        combined = combined[combined['price'] > 0]
        combined = combined[combined['name'].notna()]
        combined = combined[combined['name'].str.len() > 3]

        combined['search_text'] = (
            combined['name'].astype(str) + ' ' +
            combined['category'].astype(str) + ' ' +
            combined['brand'].astype(str)
        ).str.lower()

        combined['product_id'] = range(len(combined))
        self.products_df = combined.reset_index(drop=True)
        return self.products_df

    def create_embeddings(self, model_name='sentence-transformers/all-MiniLM-L6-v2'):
    print("Loading embedding model...")
    self.embedding_model = SentenceTransformer(model_name)
    print("Embedding model loaded.")
    batch_size = 256
    all_embs = []
    prod_texts = self.products_df['search_text'].tolist()

    if len(prod_texts) == 0:
        print("Product search texts list is empty - no embeddings to create")
        return

    for i in range(0, len(prod_texts), batch_size):
        batch = prod_texts[i:i + batch_size]
        batch_emb = self.embedding_model.encode(batch, show_progress_bar=False)
        all_embs.append(batch_emb)

    if len(all_embs) == 0:
        print("No embeddings were created, please check your data")
        return

    self.embeddings = np.vstack(all_embs)
    print(f"Created embeddings matrix of shape {self.embeddings.shape}")


    def semantic_search(self, query, top_k=10):
        query_embs = self.embedding_model.encode([query])
        sim = cosine_similarity(query_embs, self.embeddings)[0]
        idx = sim.argsort()[-top_k:][::-1]
        results = self.products_df.iloc[idx].copy()
        results['similarity_score'] = sim[idx]
        return results

    def keyword_search(self, query, top_k=10):
        q = query.lower()
        q_words = set(q.split())
        scores = []
        for _, row in self.products_df.iterrows():
            score = 0
            search_text = row['search_text']
            if q in search_text:
                score += 50
            for word in q_words:
                if len(word) > 2 and word in search_text:
                    score += 10
                    if word in row['name'].lower():
                        score += 15
            score += row['rating'] * 3
            score += np.log1p(row['reviews']) * 2
            scores.append(score)
        self.products_df['score'] = scores
        res = self.products_df[self.products_df['score'] > 0].nlargest(top_k, 'score')
        return res
class AgenticChatbot:
    def __init__(self, product_db: ProductDatabase):
        self.product_db = product_db
        self.llm_model = None
        self.tokenizer = None

    def load_llm(self, model_name="microsoft/Phi-3-mini-4k-instruct"):
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.llm_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True
        )

    def extract_intent_and_entities(self, query: str):
        query_lower = query.lower()
        intent = 'search'
        if any(word in query_lower for word in ['recommend', 'suggest', 'advise']):
            intent = 'recommend'
        elif any(word in query_lower for word in ['compare', 'difference', 'vs']):
            intent = 'compare'
        elif any(word in query_lower for word in ['cheap', 'budget', 'affordable', 'under']):
            intent = 'budget_search'
        elif any(word in query_lower for word in ['best', 'top', 'highest rated']):
            intent = 'best_products'
        elif any(word in query_lower for word in ['popular', 'trending', 'bestseller']):
            intent = 'popular'

        entities = {'category': None, 'brand': None, 'price_range': None, 'min_rating': None}
        categories = self.product_db.products_df['category'].unique()
        for cat in categories:
            if cat.lower() in query_lower:
                entities['category'] = cat
                break
        brands = self.product_db.products_df['brand'].unique()
        for brand in brands:
            if brand.lower() != 'unknown' and brand.lower() in query_lower:
                entities['brand'] = brand
                break

        import re
        price_match = re.search(r'under\s+₹?(\d+)|below\s+₹?(\d+)|less\s+than\s+₹?(\d+)', query_lower)
        if price_match:
            entities['price_range'] = int(price_match.group(1) or price_match.group(2) or price_match.group(3))

        if 'highly rated' in query_lower or 'high rating' in query_lower:
            entities['min_rating'] = 4.0
        elif 'best rated' in query_lower or 'top rated' in query_lower:
            entities['min_rating'] = 4.5

        return {'intent': intent, 'entities': entities}

    def retrieve_products(self, query: str, intent_data: dict):
        results = self.product_db.semantic_search(query, top_k=50)
        entities = intent_data['entities']

        if entities['category']:
            results = results[results['category'] == entities['category']]
        if entities['brand']:
            results = results[results['brand'] == entities['brand']]
        if entities['price_range']:
            results = results[results['price'] <= entities['price_range']]
        if entities['min_rating']:
            results = results[results['rating'] >= entities['min_rating']]

        intent = intent_data['intent']
        if intent == 'budget_search':
            results = results.sort_values('price', ascending=True)
        elif intent == 'best_products':
            results = results.sort_values('rating', ascending=False)
        elif intent == 'popular':
            results = results.sort_values('reviews', ascending=False)
        else:
            results = results.sort_values('similarity_score', ascending=False)

        return results.head(6)

    def generate_response(self, query: str, products: pd.DataFrame, intent_data: dict):
        products_context = ""
        for _, row in products.iterrows():
            products_context += f"- {row['name']} ({row['brand']}) - ₹{row['price']:,.0f} | Rating: {row['rating']}/5 ({row['reviews']} reviews)\n"

        intent_prompts = {
            'recommend': "recommend the best options from these products",
            'compare': "compare and highlight differences between these products",
            'budget_search': "suggest the most affordable and value-for-money options",
            'best_products': "highlight the top-rated products and why they're rated highly",
            'popular': "explain why these products are popular and trending",
            'search': "provide helpful information about these products"
        }
        task = intent_prompts.get(intent_data['intent'], 'provide helpful information')

        prompt = f"""<|system|>You are a helpful Amazon product assistant. Be concise, friendly, and informative.<|end|>
<|user|>The customer asked: "{query}"

Available products:
{products_context}

Please {task}. Keep your response under 150 words and focus on the most relevant details.<|end|>
<|assistant|>"""

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(self.llm_model.device)

        with torch.no_grad():
            outputs = self.llm_model.generate(
                **inputs,
                max_new_tokens=200,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id
            )
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        if "<|assistant|>" in response:
            response = response.split("<|assistant|>")[-1].strip()
        return response

    def chat(self, query: str):
        print(f"\n👤 User: {query}")
        intent_data = self.extract_intent_and_entities(query)
        print(f"🧠 Intent: {intent_data['intent']}")
        print(f"🏷️ Entities: {intent_data['entities']}")
        products = self.retrieve_products(query, intent_data)
        print(f"🔍 Found {len(products)} relevant products")

        if products.empty:
            response = f"I couldn't find any products matching '{query}'. Try different keywords or browse our categories."
            return response, pd.DataFrame()

        response = self.generate_response(query, products, intent_data)
        print(f"\n🤖 Assistant: {response}")
        return response, products
def main(dataset_path):
    print("\n" + "="*70)
    print("🛍️  AMAZON PRODUCT CHATBOT - AGENTIC LLM SYSTEM")
    print("="*70)

    db = ProductDatabase(dataset_path)
    products_df = db.load_all_csvs()

    print("\n📊 Dataset Statistics:")
    print(f"  Total Products: {len(products_df):,}")
    print(f"  Categories: {products_df['category'].nunique()}")
    print(f"  Brands: {products_df['brand'].nunique()}")
    print(f"  Price Range: ₹{products_df['price'].min():.0f} - ₹{products_df['price'].max():,.0f}")
    print(f"  Avg Rating: {products_df['rating'].mean():.2f}/5")

    db.create_embeddings()

    chatbot = AgenticChatbot(db)
    chatbot.load_llm()

    print("\n" + "="*70)
    print("✅ Chatbot is ready! Ask me anything about products.")
    print("="*70)

    example_queries = [
        "Show me best headphones under ₹5000",
        "Recommend gaming accessories",
        "What are the top rated sports shoes?",
        "Compare budget smartphones",
        "Show popular watches",
    ]

    print("\n💡 Try example queries:")
    for i, q in enumerate(example_queries, 1):
        print(f"  {i}. {q}")

    return chatbot, db

chatbot, db = main(dataset_path)
def chat_interface(chatbot):
    print("\n🗨️ Chatbot ready. Type your questions below (or 'quit' to exit):\n")
    while True:
        try:
            user_input = input("👤 You: ").strip()
            if user_input.lower() in ["quit", "exit", "bye"]:
                print("\n👋 Thank you for using Amazon Product Chatbot! Goodbye!")
                break
            if not user_input:
                continue
            response, products = chatbot.chat(user_input)
            print(f"\n🤖 {response}\n")
        except KeyboardInterrupt:
            print("\n\n👋 Chatbot stopped. Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            continue
    return chatbot

# This line should be outside the function block
chatbot = chat_interface(chatbot)
