"""
Main execution script with Cognee GraphRAG-based example retrieval
Integrates Cognee's hybrid knowledge graph + vector search instead of ChromaDB
"""

import json
import os
from openai import OpenAI
from agents_2_cognee import ArgumentMiningOrchestrator, ArgumentState  # Cognee-based agents
from tqdm import tqdm
from datetime import datetime
from difflib import SequenceMatcher

# Configuration
TRAIN_PATH = "/workspace/ashish98/ashish_ug/ayush/TANL/discourse_graph/datasets/aaec_para/aaec_para_train.json"
TEST_PATH = "/workspace/ashish98/ashish_ug/ayush/ollama/agentic_aaec/aaec_para_test.json"
OUTPUT_PATH = "aaec_cognee_graphrag_output.json"
LOG_PATH = "cognee_graphrag_log.txt"
COGNEE_DATASET = "argument_examples"  # Cognee dataset name (replaces VECTOR_DB_PATH)
MODEL = "gpt-oss:20b"
N = 5  # Number of similar examples to retrieve
EVAL_STEP = 5  # Calculate metrics every 5 examples

# --- Evaluation Utility Functions ---

def normalize(text):
    """Removes trailing periods and extra whitespace to ensure fair matching."""
    if not isinstance(text, str): 
        return text
    return text.strip().rstrip('.')

def similarity(a, b):
    """Calculates similarity ratio after normalizing both strings."""
    return SequenceMatcher(None, normalize(a), normalize(b)).ratio()

def calculate_metrics(true_data, pred_data, threshold=0.95):
    """
    Calculates ACI, ACC, ARI, and ARC metrics.
    Works with list of dicts (current processed results).
    """
    # Create lookups
    true_dict = {item['id']: item for item in true_data}
    pred_dict = {item['id']: item for item in pred_data}
    common_ids = set(true_dict.keys()) & set(pred_dict.keys())

    # Component metrics containers
    all_true_comps = []  # (type, span)
    all_pred_comps = []
    
    # Relation metrics containers
    all_true_rels = []  # (head_span, tail_span, type)
    all_pred_rels = []

    for pid in common_ids:
        t_para = true_dict[pid]
        p_para = pred_dict[pid]

        # Components
        for c in t_para['components']: all_true_comps.append((c['type'], c['span']))
        for c in p_para['components']: all_pred_comps.append((c['type'], c['span']))
        
        # Relations
        for r in t_para['relations']:
            try:
                h_span = t_para['components'][r['head']]['span']
                t_span = t_para['components'][r['tail']]['span']
                all_true_rels.append((h_span, t_span, r['type']))
            except IndexError: continue

        for r in p_para['relations']:
            try:
                h_span = p_para['components'][r['head']]['span']
                t_span = p_para['components'][r['tail']]['span']
                all_pred_rels.append((h_span, t_span, r['type']))
            except IndexError: continue

    def get_f1(true_list, pred_list, mode='exact', is_rel=False):
        if not true_list or not pred_list: return 0.0, 0.0, 0.0
        
        tp = 0
        matched_preds = set()

        for t_item in true_list:
            best_sim = 0
            best_idx = -1
            
            for i, p_item in enumerate(pred_list):
                if i in matched_preds: continue
                
                # Logic for Relations vs Components
                if not is_rel:
                    # Component Mode: t_item is (type, span) or just (span string)
                    if mode == 'exact':
                        if isinstance(t_item, tuple):
                            # ACC: Match types AND normalized spans
                            sim = 1.0 if (t_item[0] == p_item[0] and normalize(t_item[1]) == normalize(p_item[1])) else 0
                        else:
                            # ACI: Match normalized spans
                            sim = 1.0 if normalize(t_item) == normalize(p_item) else 0
                    else:  # Lenient
                        if isinstance(t_item, tuple):
                            sim = similarity(t_item[1], p_item[1]) if t_item[0] == p_item[0] else 0
                        else:
                            sim = similarity(t_item, p_item)
                else:
                    # Relation Mode: t_item is (h_span, t_span, type)
                    if mode == 'exact':
                        h_match = normalize(t_item[0]) == normalize(p_item[0])
                        t_match = normalize(t_item[1]) == normalize(p_item[1])
                        # If type exists in tuple, check it (ARC), else skip (ARI)
                        type_match = t_item[2] == p_item[2] if len(t_item) == 3 else True
                        sim = 1.0 if (h_match and t_match and type_match) else 0
                    else:  # Lenient
                        h_sim = similarity(t_item[0], p_item[0])
                        t_sim = similarity(t_item[1], p_item[1])
                        type_match = t_item[2] == p_item[2] if len(t_item) == 3 else True
                        sim = (h_sim + t_sim) / 2 if (h_sim >= threshold and t_sim >= threshold and type_match) else 0

                if sim >= (1.0 if mode == 'exact' else threshold) and sim > best_sim:
                    best_sim = sim
                    best_idx = i
            
            if best_idx != -1:
                tp += 1
                matched_preds.add(best_idx)

        precision = tp / len(pred_list) if pred_list else 0
        recall = tp / len(true_list) if true_list else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
        return precision, recall, f1

    # Calculate all permutations
    metrics = {}
    # ACI (Spans only)
    metrics['ACI_E'] = get_f1([c[1] for c in all_true_comps], [c[1] for c in all_pred_comps], 'exact')[2]
    metrics['ACI_L'] = get_f1([c[1] for c in all_true_comps], [c[1] for c in all_pred_comps], 'lenient')[2]
    # ACC (Type + Span)
    metrics['ACC_E'] = get_f1(all_true_comps, all_pred_comps, 'exact')[2]
    metrics['ACC_L'] = get_f1(all_true_comps, all_pred_comps, 'lenient')[2]
    # ARI (Head Span + Tail Span)
    metrics['ARI_E'] = get_f1([r[:2] for r in all_true_rels], [r[:2] for r in all_pred_rels], 'exact', True)[2]
    metrics['ARI_L'] = get_f1([r[:2] for r in all_true_rels], [r[:2] for r in all_pred_rels], 'lenient', True)[2]
    # ARC (Head + Tail + Type)
    metrics['ARC_E'] = get_f1(all_true_rels, all_pred_rels, 'exact', True)[2]
    metrics['ARC_L'] = get_f1(all_true_rels, all_pred_rels, 'lenient', True)[2]
    
    return metrics

# --- Core Functions ---

def load_data(path: str):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_results(results: list, path: str):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

def log_state(state: ArgumentState, log_file):
    log_file.write(f"\n{'='*80}\nExample ID: {state.id}\n{'='*80}\n\n")
    for log_entry in state.agent_logs:
        log_file.write(f"--- {log_entry['agent']} ---\nAction: {log_entry['action']}\nOutput: {log_entry['output']}\n\n")
    log_file.flush()

def state_to_output_format(state: ArgumentState) -> dict:
    components = [{"type": c.type, "start": c.start, "end": c.end, "span": c.span, "stance": c.stance} for c in state.components]
    relations = [{"type": r.type, "head": r.head, "tail": r.tail} for r in state.relations]
    return {"id": state.id, "paragraph": state.paragraph, "components": components, "relations": relations}

def main():
    print("="*80)
    print("Argument Mining Agentic Pipeline with Cognee GraphRAG Integration")
    print("="*80)
    
    print(f"✓ Using Cognee GraphRAG dataset: {COGNEE_DATASET}")
    print(f"  (Cognee manages its own storage — knowledge graph + vector index)\n")
    
    # Initialize OpenAI client
    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    
    # Load training data (for fallback if GraphRAG fails)
    train_data = load_data(TRAIN_PATH)
    print(f"✓ Loaded {len(train_data)} training examples (fallback)\n")
    
    # Load test data
    test_data = load_data(TEST_PATH)
    print(f"✓ Loaded {len(test_data)} test examples\n")
    
    # Initialize orchestrator with Cognee GraphRAG support
    orchestrator = ArgumentMiningOrchestrator(
        client=client,
        model=MODEL,
        n_shot=N,
        train_data=train_data  # Fallback data
    )
    
    results = []
    ground_truth_subset = []

    with open(LOG_PATH, 'w', encoding='utf-8') as log_file:
        log_file.write(f"Argument Mining Log with Cognee GraphRAG Integration\n")
        log_file.write(f"Started at: {datetime.now()}\n")
        log_file.write(f"Model: {MODEL}\n")
        log_file.write(f"N-shot: {N}\n")
        log_file.write(f"Cognee Dataset: {COGNEE_DATASET}\n")
        log_file.write(f"{'='*80}\n\n")
        
        pbar = tqdm(test_data, desc="Processing", unit="ex")
        for i, example in enumerate(pbar):
            try:
                state = orchestrator.process(example)
                log_state(state, log_file)
                
                res_dict = state_to_output_format(state)
                results.append(res_dict)
                ground_truth_subset.append(example)

                # Periodic Evaluation
                if (i + 1) % EVAL_STEP == 0:
                    m = calculate_metrics(ground_truth_subset, results)
                    status = (f"ACI-L: {m['ACI_L']:.2f} | ACC-L: {m['ACC_L']:.2f} | "
                              f"ARI-L: {m['ARI_L']:.2f} | ARC-L: {m['ARC_L']:.2f}")
                    pbar.set_postfix_str(status)
                    
                    tqdm.write(f"\n--- Metrics at Step {i+1} ---")
                    tqdm.write(f"{'Metric':<10} | {'Exact':<10} | {'Lenient':<10}")
                    tqdm.write("-" * 35)
                    tqdm.write(f"{'ACI':<10} | {m['ACI_E']:.4f} | {m['ACI_L']:.4f}")
                    tqdm.write(f"{'ACC':<10} | {m['ACC_E']:.4f} | {m['ACC_L']:.4f}")
                    tqdm.write(f"{'ARI':<10} | {m['ARI_E']:.4f} | {m['ARI_L']:.4f}")
                    tqdm.write(f"{'ARC':<10} | {m['ARC_E']:.4f} | {m['ARC_L']:.4f}\n")

                    # Write metrics to log file
                    metrics_log = (
                        f"\n{'#'*30}\n"
                        f"--- Metrics at Step {i+1} ---\n"
                        f"{'Metric':<10} | {'Exact':<10} | {'Lenient':<10}\n"
                        f"{'-' * 35}\n"
                        f"{'ACI':<10} | {m['ACI_E']:.4f} | {m['ACI_L']:.4f}\n"
                        f"{'ACC':<10} | {m['ACC_E']:.4f} | {m['ACC_L']:.4f}\n"
                        f"{'ARI':<10} | {m['ARI_E']:.4f} | {m['ARI_L']:.4f}\n"
                        f"{'ARC':<10} | {m['ARC_E']:.4f} | {m['ARC_L']:.4f}\n"
                        f"{'#'*30}\n\n"
                    )
                    log_file.write(metrics_log)
                    log_file.flush()

            except Exception as e:
                tqdm.write(f"Error at {example['id']}: {e}")
                results.append({"id": example['id'], "components": [], "relations": [], "error": str(e)})
                ground_truth_subset.append(example)

    save_results(results, OUTPUT_PATH)
    
    # Final summary
    print(f"\n{'='*80}")
    print("Processing Complete!")
    print(f"{'='*80}")
    print(f"Results saved to: {OUTPUT_PATH}")
    print(f"Logs saved to: {LOG_PATH}")
    print(f"Total examples processed: {len(results)}")
    print(f"{'='*80}\n")

if __name__ == "__main__":
    main()
