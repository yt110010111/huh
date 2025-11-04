import numpy as np
import pandas as pd
from collections import defaultdict
import re
from transformers import AutoTokenizer, AutoModel
import torch
from torch.utils.data import Dataset, DataLoader
from torch import nn
import torch.nn.functional as F
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ==================== Preprocessing ====================
def preprocess_text(text):
    """Basic text preprocessing"""
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9_\s\.\(\)\[\]\{\}]', ' ', text)
    return text.strip()

# ==================== TF-IDF Implementation ====================
class TFIDFRetriever:
    def __init__(self):
        self.vocabulary = {}
        self.idf = None
        self.doc_vectors = None
        
    def fit(self, documents):
        """Build vocabulary and compute IDF"""
        word_doc_count = defaultdict(int)
        all_words = set()
        
        for doc in documents:
            words = set(doc.split())
            for word in words:
                word_doc_count[word] += 1
                all_words.add(word)
        
        self.vocabulary = {word: idx for idx, word in enumerate(sorted(all_words))}
        vocab_size = len(self.vocabulary)
        
        num_docs = len(documents)
        self.idf = np.zeros(vocab_size)
        for word, idx in self.vocabulary.items():
            self.idf[idx] = np.log((num_docs + 1) / (word_doc_count[word] + 1)) + 1
        
        self.doc_vectors = np.zeros((num_docs, vocab_size))
        for doc_idx, doc in enumerate(documents):
            words = doc.split()
            word_counts = defaultdict(int)
            for word in words:
                if word in self.vocabulary:
                    word_counts[word] += 1
            
            max_count = max(word_counts.values()) if word_counts else 1
            for word, count in word_counts.items():
                vocab_idx = self.vocabulary[word]
                tf = count / max_count
                self.doc_vectors[doc_idx, vocab_idx] = tf * self.idf[vocab_idx]
        
        norms = np.linalg.norm(self.doc_vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1
        self.doc_vectors = self.doc_vectors / norms
    
    def transform_query(self, query):
        """Transform query to TF-IDF vector"""
        words = query.split()
        word_counts = defaultdict(int)
        for word in words:
            if word in self.vocabulary:
                word_counts[word] += 1
        
        query_vector = np.zeros(len(self.vocabulary))
        max_count = max(word_counts.values()) if word_counts else 1
        
        for word, count in word_counts.items():
            if word in self.vocabulary:
                vocab_idx = self.vocabulary[word]
                tf = count / max_count
                query_vector[vocab_idx] = tf * self.idf[vocab_idx]
        
        norm = np.linalg.norm(query_vector)
        if norm > 0:
            query_vector = query_vector / norm
        
        return query_vector
    
    def retrieve(self, query, top_k=10):
        """Retrieve top-k documents"""
        query_vector = self.transform_query(query)
        scores = np.dot(self.doc_vectors, query_vector)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return top_indices, scores[top_indices]

# ==================== BM25 Implementation ====================
class BM25Retriever:
    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.vocabulary = {}
        self.doc_freqs = None
        self.doc_lens = None
        self.avgdl = 0
        self.doc_term_freqs = []
        self.N = 0
        
    def fit(self, documents):
        """Build index for BM25"""
        self.N = len(documents)
        word_doc_count = defaultdict(int)
        all_words = set()
        
        for doc in documents:
            words = doc.split()
            unique_words = set(words)
            for word in unique_words:
                word_doc_count[word] += 1
                all_words.add(word)
        
        self.vocabulary = {word: idx for idx, word in enumerate(sorted(all_words))}
        vocab_size = len(self.vocabulary)
        
        self.doc_freqs = np.zeros(vocab_size)
        for word, idx in self.vocabulary.items():
            self.doc_freqs[idx] = word_doc_count[word]
        
        self.doc_lens = np.zeros(self.N)
        self.doc_term_freqs = []
        
        for doc_idx, doc in enumerate(documents):
            words = doc.split()
            self.doc_lens[doc_idx] = len(words)
            
            term_freq = defaultdict(int)
            for word in words:
                if word in self.vocabulary:
                    term_freq[word] += 1
            
            self.doc_term_freqs.append(term_freq)
        
        self.avgdl = np.mean(self.doc_lens)
    
    def retrieve(self, query, top_k=10):
        """Retrieve top-k documents using BM25"""
        query_words = query.split()
        scores = np.zeros(self.N)
        
        for word in query_words:
            if word not in self.vocabulary:
                continue
            
            vocab_idx = self.vocabulary[word]
            df = self.doc_freqs[vocab_idx]
            idf = np.log((self.N - df + 0.5) / (df + 0.5) + 1.0)
            
            for doc_idx in range(self.N):
                tf = self.doc_term_freqs[doc_idx].get(word, 0)
                doc_len = self.doc_lens[doc_idx]
                
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / self.avgdl)
                
                scores[doc_idx] += idf * (numerator / denominator)
        
        top_indices = np.argsort(scores)[::-1][:top_k]
        return top_indices, scores[top_indices]

# ==================== Dense Retrieval ====================
class CodeBERTRetriever:
    def __init__(self, model_name='microsoft/codebert-base', device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device)
        self.model.eval()
        self.doc_embeddings = None
        
    def encode(self, texts, batch_size=32, max_length=512):
        """Encode texts to embeddings"""
        embeddings = []
        
        for i in tqdm(range(0, len(texts), batch_size), desc="Encoding"):
            batch_texts = texts[i:i+batch_size]
            inputs = self.tokenizer(batch_texts, padding=True, truncation=True, 
                                   max_length=max_length, return_tensors='pt')
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                batch_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                embeddings.append(batch_embeddings)
        
        return np.vstack(embeddings)
    
    def fit(self, documents):
        """Encode all documents"""
        self.doc_embeddings = self.encode(documents)
        norms = np.linalg.norm(self.doc_embeddings, axis=1, keepdims=True)
        self.doc_embeddings = self.doc_embeddings / (norms + 1e-8)
    
    def retrieve(self, query, top_k=10):
        """Retrieve top-k documents"""
        query_embedding = self.encode([query])
        query_embedding = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
        
        scores = np.dot(self.doc_embeddings, query_embedding.T).squeeze()
        top_indices = np.argsort(scores)[::-1][:top_k]
        return top_indices, scores[top_indices]

# ==================== Fine-tuned Dense Retrieval ====================
class ContrastiveDataset(Dataset):
    def __init__(self, queries, codes, tokenizer, max_length=512):
        self.queries = queries
        self.codes = codes
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.queries)
    
    def __getitem__(self, idx):
        query = self.queries[idx]
        code = self.codes[idx]
        
        query_encoding = self.tokenizer(query, padding='max_length', truncation=True,
                                       max_length=self.max_length, return_tensors='pt')
        code_encoding = self.tokenizer(code, padding='max_length', truncation=True,
                                      max_length=self.max_length, return_tensors='pt')
        
        return {
            'query_input_ids': query_encoding['input_ids'].squeeze(),
            'query_attention_mask': query_encoding['attention_mask'].squeeze(),
            'code_input_ids': code_encoding['input_ids'].squeeze(),
            'code_attention_mask': code_encoding['attention_mask'].squeeze()
        }

class FineTunedCodeBERTRetriever:
    def __init__(self, model_name='microsoft/codebert-base', device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device)
        self.doc_embeddings = None
        
    def train(self, train_queries, train_codes, epochs=3, batch_size=16, lr=2e-5):
        """Fine-tune model with contrastive learning"""
        dataset = ContrastiveDataset(train_queries, train_codes, self.tokenizer)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr)
        self.model.train()
        
        for epoch in range(epochs):
            total_loss = 0
            for batch in tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}"):
                query_input_ids = batch['query_input_ids'].to(self.device)
                query_attention_mask = batch['query_attention_mask'].to(self.device)
                code_input_ids = batch['code_input_ids'].to(self.device)
                code_attention_mask = batch['code_attention_mask'].to(self.device)
                
                query_outputs = self.model(query_input_ids, attention_mask=query_attention_mask)
                code_outputs = self.model(code_input_ids, attention_mask=code_attention_mask)
                
                query_embeddings = query_outputs.last_hidden_state[:, 0, :]
                code_embeddings = code_outputs.last_hidden_state[:, 0, :]
                
                query_embeddings = F.normalize(query_embeddings, p=2, dim=1)
                code_embeddings = F.normalize(code_embeddings, p=2, dim=1)
                
                temperature = 0.05
                similarity = torch.matmul(query_embeddings, code_embeddings.T) / temperature
                labels = torch.arange(similarity.size(0)).to(self.device)
                
                loss = F.cross_entropy(similarity, labels)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            print(f"Epoch {epoch+1}, Average Loss: {total_loss/len(dataloader):.4f}")
        
        self.model.eval()
    
    def encode(self, texts, batch_size=32, max_length=512):
        """Encode texts to embeddings"""
        embeddings = []
        
        for i in tqdm(range(0, len(texts), batch_size), desc="Encoding"):
            batch_texts = texts[i:i+batch_size]
            inputs = self.tokenizer(batch_texts, padding=True, truncation=True,
                                   max_length=max_length, return_tensors='pt')
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                batch_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                embeddings.append(batch_embeddings)
        
        return np.vstack(embeddings)
    
    def fit(self, documents):
        """Encode all documents"""
        self.doc_embeddings = self.encode(documents)
        norms = np.linalg.norm(self.doc_embeddings, axis=1, keepdims=True)
        self.doc_embeddings = self.doc_embeddings / (norms + 1e-8)
    
    def retrieve(self, query, top_k=10):
        """Retrieve top-k documents"""
        query_embedding = self.encode([query])
        query_embedding = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
        
        scores = np.dot(self.doc_embeddings, query_embedding.T).squeeze()
        top_indices = np.argsort(scores)[::-1][:top_k]
        return top_indices, scores[top_indices]

# ==================== Main Execution ====================
def main():
    print("Loading data...")
    code_snippets = pd.read_csv('code_snippets.csv')
    train_queries = pd.read_csv('train_queries.csv')
    test_queries = pd.read_csv('test_queries.csv')
    
    print(f"\nDataset info:")
    print(f"code_snippets: {len(code_snippets)} rows, columns: {code_snippets.columns.tolist()}")
    print(f"train_queries: {len(train_queries)} rows, columns: {train_queries.columns.tolist()}")
    print(f"test_queries: {len(test_queries)} rows, columns: {test_queries.columns.tolist()}")
    
    # Preprocess
    print("\nPreprocessing...")
    code_snippets['processed_code'] = code_snippets['code'].apply(preprocess_text)
    train_queries['processed_query'] = train_queries['query'].apply(preprocess_text)
    test_queries['processed_query'] = test_queries['query'].apply(preprocess_text)
    
    documents = code_snippets['processed_code'].tolist()
    code_ids = code_snippets['code_id'].tolist()
    
    # 確保 test_queries 有 query_id，如果沒有則創建
    if 'query_id' not in test_queries.columns:
        print("Creating query_id column for test_queries (1-based indexing)...")
        test_queries['query_id'] = range(1, len(test_queries) + 1)
    
    # ==================== TF-IDF ====================
    print("\n=== TF-IDF Retrieval ===")
    tfidf = TFIDFRetriever()
    tfidf.fit(documents)
    
    tfidf_results = []
    for _, row in tqdm(test_queries.iterrows(), total=len(test_queries), desc="TF-IDF"):
        query = row['processed_query']
        query_id = row['query_id']
        top_indices, _ = tfidf.retrieve(query, top_k=10)
        top_code_ids = [code_ids[i] for i in top_indices]
        tfidf_results.append({'query_id': int(query_id), 'code_id': ' '.join(map(str, top_code_ids))})
    
    df_tfidf = pd.DataFrame(tfidf_results)
    df_tfidf.to_csv('tfidf_results.csv', index=False)
    print(f"Saved: tfidf_results.csv ({len(df_tfidf)} rows)")
    
    # ==================== BM25 ====================
    print("\n=== BM25 Retrieval ===")
    bm25 = BM25Retriever()
    bm25.fit(documents)
    
    bm25_results = []
    for _, row in tqdm(test_queries.iterrows(), total=len(test_queries), desc="BM25"):
        query = row['processed_query']
        query_id = row['query_id']
        top_indices, _ = bm25.retrieve(query, top_k=10)
        top_code_ids = [code_ids[i] for i in top_indices]
        bm25_results.append({'query_id': int(query_id), 'code_id': ' '.join(map(str, top_code_ids))})
    
    df_bm25 = pd.DataFrame(bm25_results)
    df_bm25.to_csv('bm25_results.csv', index=False)
    print(f"Saved: bm25_results.csv ({len(df_bm25)} rows)")
    
    # ==================== Dense Retrieval (CodeBERT) ====================
    print("\n=== Dense Retrieval (CodeBERT) ===")
    codebert = CodeBERTRetriever()
    codebert.fit(code_snippets['code'].tolist())
    
    dense_results = []
    for _, row in tqdm(test_queries.iterrows(), total=len(test_queries), desc="CodeBERT"):
        query = row['query']
        query_id = row['query_id']
        top_indices, _ = codebert.retrieve(query, top_k=10)
        top_code_ids = [code_ids[i] for i in top_indices]
        dense_results.append({'query_id': int(query_id), 'code_id': ' '.join(map(str, top_code_ids))})
    
    df_dense = pd.DataFrame(dense_results)
    df_dense.to_csv('dense_results.csv', index=False)
    print(f"Saved: dense_results.csv ({len(df_dense)} rows)")
    
    # ==================== Fine-tuned Dense Retrieval ====================
    print("\n=== Fine-tuned Dense Retrieval ===")
    
    train_query_texts = train_queries['query'].tolist()
    train_code_texts = train_queries['code'].tolist()
    
    print(f"Training pairs: {len(train_query_texts)}")
    
    if len(train_query_texts) > 0:
        finetuned = FineTunedCodeBERTRetriever()
        finetuned.train(train_query_texts, train_code_texts, epochs=3, batch_size=8)
        finetuned.fit(code_snippets['code'].tolist())
        
        finetuned_results = []
        for _, row in tqdm(test_queries.iterrows(), total=len(test_queries), desc="Fine-tuned"):
            query = row['query']
            query_id = row['query_id']
            retrieved_indices, _ = finetuned.retrieve(query, top_k=10)
            top_code_ids = [code_ids[i] for i in retrieved_indices]
            finetuned_results.append({
                'query_id': int(query_id), 
                'code_id': ' '.join(map(str, top_code_ids))
            })
        
        df_finetuned = pd.DataFrame(finetuned_results)
        df_finetuned.to_csv('finetuned_results.csv', index=False)
        print(f"Saved: finetuned_results.csv ({len(df_finetuned)} rows)")
    else:
        print("Error: No valid training pairs found.")
    
    print("\n" + "="*60)
    print("All retrieval methods completed!")
    print("="*60)

if __name__ == "__main__":
    main()