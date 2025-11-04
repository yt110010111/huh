import pandas as pd
import numpy as np
from collections import defaultdict

def load_ground_truth(train_queries_path='train_queries.csv', code_snippets_path='code_snippets.csv', debug=True):
    """
    載入 ground truth 並建立 query_id → code_id 的對應
    """
    print("\nLoading datasets...")
    train_queries = pd.read_csv(train_queries_path)
    code_snippets = pd.read_csv(code_snippets_path)
    
    print(f"train_queries columns: {train_queries.columns.tolist()}")
    print(f"code_snippets columns: {code_snippets.columns.tolist()}")
    print(f"train_queries shape: {train_queries.shape}")
    print(f"code_snippets shape: {code_snippets.shape}")
    
    # 處理 code_snippets：建立 code → code_id 對應表
    code_to_id = {}
    for idx, row in code_snippets.iterrows():
        code = str(row['code']).strip()
        code_id = row['code_id']
        code_to_id[code] = code_id
    print(f"\nBuilt code_to_id mapping with {len(code_to_id)} entries")
    
    # Ground truth 建立
    ground_truth = {}
    unmatched = []  # 用來記錄沒有匹配到的 code
    
    if 'query_id' in train_queries.columns:
        print("Using 'query_id' column from train_queries.csv")
        for idx, row in train_queries.iterrows():
            query_id = int(row['query_id'])
            code = str(row['code']).strip()
            code_id = code_to_id.get(code)
            if code_id:
                ground_truth[query_id] = code_id
            else:
                unmatched.append((query_id, code))
    else:
        print("No 'query_id' column found, using 1-based index as query_id")
        for idx, row in train_queries.iterrows():
            query_id = idx + 1
            code = str(row['code']).strip()
            code_id = code_to_id.get(code)
            if code_id:
                ground_truth[query_id] = code_id
            else:
                unmatched.append((query_id, code))
    
    print(f"\nGround truth mapping created:")
    print(f"  - Total entries: {len(ground_truth)}")
    if len(ground_truth) > 0:
        sample_items = list(ground_truth.items())[:3]
        print(f"  - Sample entries: {sample_items}")
    
    # 🔍 Debug 模式：印出匹配問題
    if debug and unmatched:
        print("\n⚠ Unmatched code entries found!")
        print(f"  Total unmatched: {len(unmatched)} (showing up to 5 examples)")
        for qid, code in unmatched[:5]:
            print(f"  - query_id {qid}: code snippet not matched\n    '{code[:80]}'...")
            
            # 額外嘗試模糊搜尋（方便你了解有沒有近似匹配）
            similar = [cid for c, cid in code_to_id.items() if code[:30] in c or c[:30] in code]
            if similar:
                print(f"    🔸 Possible fuzzy matches found: {len(similar)} → e.g. {similar[:3]}")
            else:
                print("    ⚫ No similar code found in code_snippets.csv")
    
    return ground_truth
import pandas as pd
import numpy as np
from collections import defaultdict

def load_ground_truth(train_queries_path='train_queries.csv', code_snippets_path='code_snippets.csv'):
    """
    載入 ground truth
    train_queries.csv 包含 query 和對應的 code
    需要將 code 映射回 code_id
    """
    print("\nLoading datasets...")
    train_queries = pd.read_csv(train_queries_path)
    code_snippets = pd.read_csv(code_snippets_path)
    
    print(f"train_queries columns: {train_queries.columns.tolist()}")
    print(f"code_snippets columns: {code_snippets.columns.tolist()}")
    print(f"train_queries shape: {train_queries.shape}")
    print(f"code_snippets shape: {code_snippets.shape}")
    
    # 建立 code 到 code_id 的映射
    # 注意：需要處理可能的空格和換行符問題
    code_to_id = {}
    for idx, row in code_snippets.iterrows():
        code = str(row['code']).strip()
        code_id = row['code_id']
        code_to_id[code] = code_id
    
    print(f"\nBuilt code_to_id mapping with {len(code_to_id)} entries")
    
    # 建立 query_id 到 code_id 的映射（ground truth）
    ground_truth = {}
    
    # 檢查 train_queries 是否有 query_id 欄位
    if 'query_id' in train_queries.columns:
        print("Using 'query_id' column from train_queries.csv")
        for idx, row in train_queries.iterrows():
            query_id = int(row['query_id'])
            code = str(row['code']).strip()
            code_id = code_to_id.get(code, None)
            if code_id is not None:
                ground_truth[query_id] = code_id
            else:
                # 嘗試模糊匹配
                for stored_code, stored_id in code_to_id.items():
                    if code in stored_code or stored_code in code:
                        ground_truth[query_id] = stored_id
                        break
    else:
        print("No 'query_id' column found, using 1-based index as query_id")
        for idx, row in train_queries.iterrows():
            query_id = idx + 1  # 1-based indexing
            code = str(row['code']).strip()
            code_id = code_to_id.get(code, None)
            if code_id is not None:
                ground_truth[query_id] = code_id
            else:
                # 嘗試模糊匹配
                for stored_code, stored_id in code_to_id.items():
                    if code in stored_code or stored_code in code:
                        ground_truth[query_id] = stored_id
                        break
    
    print(f"\nGround truth mapping created:")
    print(f"  - Total entries: {len(ground_truth)}")
    if len(ground_truth) > 0:
        sample_items = list(ground_truth.items())[:3]
        print(f"  - Sample entries: {sample_items}")
    
    return ground_truth

def calculate_recall_at_k(predictions_path, ground_truth, k=10):
    """
    計算 Recall@K
    
    Args:
        predictions_path: 預測結果的 CSV 檔案路徑
        ground_truth: dict, {query_id: ground_truth_code_id}
        k: top-k 結果
    
    Returns:
        recall: Recall@K 分數
        details: 每個 query 的詳細結果
    """
    predictions = pd.read_csv(predictions_path)
    
    print(f"\n  Loading predictions from {predictions_path}")
    print(f"  Predictions shape: {predictions.shape}")
    print(f"  Predictions columns: {predictions.columns.tolist()}")
    
    correct = 0
    total = 0
    details = []
    
    for idx, row in predictions.iterrows():
        query_id = int(row['query_id'])
        predicted_code_ids_str = str(row['code_id']).strip()
        predicted_code_ids = predicted_code_ids_str.split()
        
        # 取前 k 個結果
        predicted_code_ids = predicted_code_ids[:k]
        
        # 檢查該 query_id 是否在 ground truth 中
        if query_id not in ground_truth:
            # print(f"  Warning: query_id {query_id} not found in ground truth")
            continue
        
        gt_code_id = ground_truth[query_id]
        total += 1
        
        # 將 predicted_code_ids 轉換為整數進行比較
        predicted_code_ids_int = []
        for cid in predicted_code_ids:
            try:
                predicted_code_ids_int.append(int(cid))
            except:
                pass
        
        # 檢查 ground truth code_id 是否在預測的 top-k 中
        hit = 1 if int(gt_code_id) in predicted_code_ids_int else 0
        correct += hit
        
        details.append({
            'query_id': query_id,
            'ground_truth': gt_code_id,
            'predictions': predicted_code_ids,
            'hit': hit
        })
    
    recall = correct / total if total > 0 else 0
    print(f"  Evaluated {total} queries, {correct} hits")
    return recall, details

def evaluate_all_methods(ground_truth):
    """評估所有方法"""
    methods = {
        'TF-IDF': 'tfidf_results.csv',
        'BM25': 'bm25_results.csv',
        'Dense (CodeBERT)': 'dense_results.csv',
        'Fine-tuned': 'finetuned_results.csv'
    }
    
    results = {}
    
    print("\n" + "=" * 60)
    print("Evaluation Results (Recall@10)")
    print("=" * 60)
    
    for method_name, file_path in methods.items():
        try:
            recall, details = calculate_recall_at_k(file_path, ground_truth, k=10)
            results[method_name] = {
                'recall': recall,
                'details': details
            }
            print(f"{method_name:20s}: {recall:.4f} ({recall*100:.2f}%)")
        except FileNotFoundError:
            print(f"{method_name:20s}: File not found ({file_path})")
        except Exception as e:
            print(f"{method_name:20s}: Error - {str(e)}")
            import traceback
            traceback.print_exc()
    
    print("=" * 60)
    
    return results

def save_detailed_results(results, output_path='evaluation_details.csv'):
    """儲存詳細評估結果"""
    all_details = []
    
    for method_name, result_data in results.items():
        for detail in result_data['details']:
            all_details.append({
                'method': method_name,
                'query_id': detail['query_id'],
                'ground_truth': detail['ground_truth'],
                'predictions': ' '.join(map(str, detail['predictions'])),
                'hit': detail['hit']
            })
    
    if len(all_details) > 0:
        df = pd.DataFrame(all_details)
        df.to_csv(output_path, index=False)
        print(f"\nDetailed results saved to: {output_path}")
    else:
        print("\nNo details to save.")

def analyze_performance(results):
    """分析各方法的性能"""
    if not results:
        print("\nNo results to analyze.")
        return
    
    print("\n" + "=" * 60)
    print("Performance Analysis")
    print("=" * 60)
    
    # 找出最佳方法
    valid_results = {k: v for k, v in results.items() if len(v['details']) > 0}
    if valid_results:
        best_method = max(valid_results.items(), key=lambda x: x[1]['recall'])
        print(f"Best Method: {best_method[0]} with Recall@10 = {best_method[1]['recall']:.4f}")
    
    # 計算各方法的 hit distribution
    print("\nHit Distribution:")
    for method_name, result_data in results.items():
        details = result_data['details']
        hits = sum(d['hit'] for d in details)
        total = len(details)
        print(f"{method_name:20s}: {hits}/{total} queries retrieved correctly")
    
    print("=" * 60)

def main():
    print("="*60)
    print("Code Retrieval Evaluation Script")
    print("="*60)
    
    print("\nStep 1: Loading ground truth from train_queries.csv...")
    ground_truth = load_ground_truth()
    print(f"\nLoaded {len(ground_truth)} ground truth pairs")
    
    if len(ground_truth) == 0:
        print("\n⚠ WARNING: No ground truth pairs loaded!")
        print("Please check:")
        print("1. train_queries.csv has 'code' column")
        print("2. code_snippets.csv has 'code_id' and 'code' columns")
        print("3. The 'code' values in train_queries match those in code_snippets")
        return
    
    print("\nStep 2: Evaluating all retrieval methods...")
    # 評估所有方法
    results = evaluate_all_methods(ground_truth)
    
    # 儲存詳細結果
    if results:
        print("\nStep 3: Saving detailed results...")
        save_detailed_results(results)
        
        print("\nStep 4: Analyzing performance...")
        analyze_performance(results)
    else:
        print("\n⚠ No results to analyze.")

if __name__ == "__main__":
    main()