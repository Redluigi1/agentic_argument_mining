"""
RAG Vector Database for Argument Mining
Uses DMRST parser to build EDU discourse graphs, then combines
knowledge graph + vector search for hybrid retrieval.

Discourse similarity: Spectral Graph Similarity (order-invariant)
"""

import json
import os
import sys
import re
import pickle
import time
import numpy as np
import torch
import chromadb
import networkx as nx
from chromadb.config import Settings
from typing import List, Dict, Any, Tuple, Optional
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel

# ---------------------------------------------------------------------------
# DMRST Parser paths 
# ---------------------------------------------------------------------------
DENIM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), 
                                           "../../DENIM"))
DMRST_ROOT = os.path.join(DENIM_ROOT, "DMRST_Parser-main")
DMRST_MODEL_PATH = os.path.join(DMRST_ROOT, "depth_mode", "Savings",
                                 "multi_all_checkpoint.torchsave")
DMRST_ROBERTA_PATH = os.path.join(DMRST_ROOT, "pretrained_model",
                                   "xlm-roberta-base")

# RST relation → coarse class mapping 
RELATION_MAPPING_18 = {
    "Attribution": [0, 34],
    "Background": [8, 14],
    "Cause": [2, 3, 6],
    "Comparison": [19, 22, 37],
    "Condition": [5, 18, 23],
    "Contrast": [15, 21, 33],
    "Elaboration": [7, 10],
    "Enablement": [1, 26],
    "Evaluation": [11, 16, 38],
    "Explanation": [12, 20, 25],
    "Joint": [36],
    "Manner-Means": [30, 35],
    "Same-Unit": [31],
    "Summary": [24, 32, 41],
    "Temporal": [4, 27, 28],
    "TextualOrganization": [13],
    "Topic-Change": [39, 40],
    "Topic-Comment": [9, 17, 29],
}

# 18-class → 5 coarse categories
RELATION_DICT_5 = {
    'Structural': ['Joint', 'TextualOrganization', 'Topic-Change', 'Same-Unit'],
    'Contrast': ['Contrast', 'Comparison'],
    'Temporal': ['Temporal'],
    'Cause': ['Cause', 'Explanation', 'Enablement', 'Condition'],
    'Expansion': ['Background', 'Elaboration', 'Evaluation', 'Summary', 'Topic-Comment', 'Attribution', 'Manner-Means'],
}

# Index mapping for the 5 coarse categories (positions in the 18-class vector)
RELATION_MAPPING_5 = {
    'Structural': [10, 12, 15, 16],        # Joint, Same-Unit, TextualOrganization, Topic-Change
    'Contrast': [3, 5],                    # Comparison, Contrast
    'Temporal': [14],                      # Temporal
    'Cause': [2, 4, 7, 9],                 # Cause, Condition, Enablement, Explanation
    'Expansion': [0, 1, 6, 8, 11, 13, 17], # Attribution, Background, Elaboration, Evaluation, Manner-Means, Summary, Topic-Comment
}



class DMRSTParserWrapper:
   

    def __init__(self, device: str = "cuda:0"):
        self.device = device
        self.model = None
        self.tokenizer = None
        self._loaded = False

    def load(self):
       
        if self._loaded:
            return

        
        if DMRST_ROOT not in sys.path:
            sys.path.insert(0, DMRST_ROOT)

        import config  
        from model_depth import ParsingNet

        print("Loading XLM-RoBERTa for DMRST …")
        bert_tokenizer = AutoTokenizer.from_pretrained(DMRST_ROBERTA_PATH,
                                                       use_fast=True)
        bert_model = AutoModel.from_pretrained(DMRST_ROBERTA_PATH)
        bert_model = bert_model.to(self.device)
        for p in bert_model.parameters():
            p.requires_grad = False

        print("Loading DMRST ParsingNet …")
        model = ParsingNet(bert_model, bert_tokenizer=bert_tokenizer)
        model = model.to(self.device)
        checkpoint = torch.load(DMRST_MODEL_PATH,
                                map_location=self.device)
        model.load_state_dict(checkpoint, strict=False)
        model.eval()

        self.model = model
        self.tokenizer = bert_tokenizer
        self._loaded = True
        print("✓ DMRST parser loaded successfully")


    def _inference_batch(self, paragraphs: List[str], batch_size: int = 1):
        
        input_sentences = [self.tokenizer.tokenize(p, add_special_tokens=False)
                           for p in paragraphs]
        all_seg, all_tree, all_logits = [], [], []
        n_loops = int(np.ceil(len(input_sentences) / batch_size))

        with torch.no_grad():
            for loop in range(n_loops):
                s = loop * batch_size
                e = min((loop + 1) * batch_size, len(input_sentences))
                batch = input_sentences[s:e]
                _, _, SPAN, _, seg_pred, logits = self.model.TestingLoss(
                    batch, input_EDU_breaks=None, LabelIndex=None,
                    ParsingIndex=None, GenerateTree=True,
                    use_pred_segmentation=True)
                all_seg.extend(seg_pred)
                all_tree.extend(SPAN)
                all_logits.extend(logits)

        return input_sentences, all_seg, all_tree, all_logits

    # -- build EDU discourse graph for ONE paragraph --
    def build_edu_graph(self, paragraph: str) -> Optional[np.ndarray]:

        try:
            tokens_list, segs, trees, logits_list = self._inference_batch(
                [paragraph], batch_size=1)
        except Exception as exc:
            print(f"  DMRST inference error: {exc}")
            return None

        tokens = tokens_list[0]
        seg = segs[0]
        tree_pred = trees[0]
        logits = logits_list[0]

       
        mapped_logits = []
        for j in range(len(logits)):
            row = torch.zeros(18).to(self.device)
            a_rel = logits[j][0]
            for k, mlist in enumerate(RELATION_MAPPING_18.values()):
                row[k] = torch.sum(a_rel[mlist])
            mapped_logits.append(row.cpu().numpy())

        logits_np = list(mapped_logits)       

    
        start = 0
        EDU_text = []
        for end_idx in seg:
            sentence = tokens[start:end_idx + 1]
            EDU_text.append("".join(sentence).replace("▁", " ").strip())
            start = end_idx + 1
        if start < len(tokens):
            EDU_text.append("".join(tokens[start:]).replace("▁", " ").strip())

        # ---------- parse RST tree string -----------
        if not tree_pred:
            # Only one EDU → flat graph
            EDU_graph = np.zeros((3, len(EDU_text), len(EDU_text)))
            for i in range(len(EDU_text)):
                EDU_graph[0, i, i] = 1
            return EDU_graph

        assert len(tree_pred) == 1 if isinstance(tree_pred, list) \
            else True
        tree_str = tree_pred if isinstance(tree_pred, str) else tree_pred[0] \
            if isinstance(tree_pred, list) else tree_pred

        contents = re.findall(r'\(([^)]+)\)', str(tree_str))
        RST_tree = []
        for item in contents:
            sub_items = item.split(',')
            sub_result = []
            for si in sub_items:
                sub_result.append(tuple(re.split(r'[:=]', si)))
            RST_tree.append(tuple(sub_result))

        # ---------- merge operations 
        def _get_RST_category(c1, c2):
            n1, n2 = c1[1], c2[1]
            if n1 == 'Nucleus' and n2 == 'Nucleus':
                return c1[2]
            elif n1 == 'Nucleus' and n2 == 'Satellite':
                return c2[2]
            elif n1 == 'Satellite' and n2 == 'Nucleus':
                return c1[2]
            raise ValueError

        def _get_relation(cat):
            for ki, vals in enumerate(RELATION_DICT_5.values()):
                if cat in vals:
                    return ki, True
            return 0, False

        def _update_span(idx, merged):
            return idx - 1 if idx >= merged else idx

        if RST_tree:
            done = False
            while not done:
                if not RST_tree:
                    break
                for idx, rel in enumerate(RST_tree):
                    done = True
                    c1, c2 = rel[0], rel[1]
                    if c1[0] != c1[3] or c2[0] != c2[3]:
                        continue
                    try:
                        cat = _get_RST_category(c1, c2)
                    except ValueError:
                        RST_tree.pop(idx)
                        if idx < len(logits_np):
                            logits_np.pop(idx)
                        done = False
                        break
                    _, is_cat = _get_relation(cat)
                    if not is_cat:
                        RST_tree.pop(idx)
                        if idx < len(logits_np):
                            logits_np.pop(idx)
                        done = False
                        # merge EDU text
                        merge_idx = int(c1[0]) - 1
                        if merge_idx < len(EDU_text) - 1:
                            t1 = EDU_text.pop(merge_idx)
                            t2 = EDU_text.pop(merge_idx)
                            EDU_text.insert(merge_idx, t1 + " " + t2)
                        # update spans in remaining tree
                        new_tree, new_log = [], []
                        for i, ur in enumerate(RST_tree):
                            uc1, uc2 = ur[0], ur[1]
                            nc1 = (str(_update_span(int(uc1[0]), int(c2[0]))),
                                   uc1[1], uc1[2],
                                   str(_update_span(int(uc1[3]), int(c2[0]))))
                            nc2 = (str(_update_span(int(uc2[0]), int(c2[0]))),
                                   uc2[1], uc2[2],
                                   str(_update_span(int(uc2[3]), int(c2[0]))))
                            new_tree.append((nc1, nc2))
                            if i < len(logits_np):
                                new_log.append(logits_np[i])
                        RST_tree = new_tree
                        logits_np = new_log
                        break

        logits_arr = np.array(logits_np) if logits_np else np.zeros((0, 18))

        # ---------- build 5-channel EDU graph -----------
        n_edu = len(EDU_text)
        EDU_graph = np.zeros((5, n_edu, n_edu))
        for i in range(n_edu):
            EDU_graph[0, i, i] = 1  # self-loop on Structural channel

        for k, rel in enumerate(RST_tree):
            c1, c2 = rel[0], rel[1]
            if k >= len(logits_arr):
                break
            for i in range(int(c1[0]) - 1, int(c1[3])):
                for j in range(int(c2[0]) - 1, int(c2[3])):
                    if i >= n_edu or j >= n_edu:
                        continue
                    for ri, rlist in enumerate(RELATION_MAPPING_5.values()):
                        val = np.sum(logits_arr[k, rlist])
                        EDU_graph[ri, i, j] = val
                        EDU_graph[ri, j, i] = val

        return EDU_graph

    def build_edu_graphs_batch(self, paragraphs: List[str],
                                batch_size: int = 1
                                ) -> List[Optional[np.ndarray]]:
       
        results = []
        for p in tqdm(paragraphs, desc="  └─ DMRST parsing", unit="para"):
            results.append(self.build_edu_graph(p))
        return results


# ============================================================================
# Spectral Graph Similarity 
# ============================================================================
def _spectral_fingerprint(channel_matrix: np.ndarray) -> np.ndarray:

  
    sym = (channel_matrix + channel_matrix.T) / 2.0
    try:
        eigenvalues = np.linalg.eigvalsh(sym)  # real eigenvalues for symmetric
    except np.linalg.LinAlgError:
        eigenvalues = np.zeros(sym.shape[0])
    # Sort by descending absolute value
    eigenvalues = eigenvalues[np.argsort(-np.abs(eigenvalues))]
    return eigenvalues


def discourse_graph_similarity(g1: Optional[np.ndarray],
                                g2: Optional[np.ndarray]) -> float:
    """
    Compare two EDU discourse graphs (3×N×N) using Spectral Graph Similarity.
    
    For each of the 3 channels:
      1. Compute sorted eigenvalues (spectral fingerprint)
      2. Pad the shorter vector with zeros (= "less structure")
      3. Compute cosine similarity between the two fingerprints
    
    Returns the average cosine similarity across channels, in [0, 1].
    This is ORDER-INVARIANT: it does not depend on EDU ordering.
    """
    if g1 is None or g2 is None:
        return 0.0
    if g1.size == 0 or g2.size == 0:
        return 0.0

    channel_sims = []
    for ch in range(g1.shape[0]):
        eig1 = _spectral_fingerprint(g1[ch])
        eig2 = _spectral_fingerprint(g2[ch])

        # Pad the shorter eigenvalue vector with zeros
        n = max(len(eig1), len(eig2))
        if n == 0:
            channel_sims.append(1.0)
            continue

        v1 = np.zeros(n)
        v2 = np.zeros(n)
        v1[:len(eig1)] = eig1
        v2[:len(eig2)] = eig2

        # Cosine similarity
        dot = np.dot(v1, v2)
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)

        if norm1 < 1e-10 or norm2 < 1e-10:
            # Both near-zero → identical trivial structure
            channel_sims.append(1.0 if (norm1 < 1e-10 and norm2 < 1e-10) else 0.0)
        else:
            cos_sim = dot / (norm1 * norm2)
            # Clamp to [0, 1] (negative cosine → dissimilar structures)
            channel_sims.append(max(0.0, float(cos_sim)))

    return float(np.mean(channel_sims))


# ============================================================================
# Main RAG class
# ============================================================================
class RAGVectorDB:
    """
    Hybrid retrieval store:
      – ChromaDB   : paragraph embeddings for semantic search
      – NetworkX   : knowledge graph with EDU discourse structure
      – DMRST      : builds discourse graphs for each example
      – Similarity : Spectral Graph Similarity (order-invariant)
    """

    def __init__(self,
                 persist_directory: str = "./argument_mining_rag_db",
                 collection_name: str = "rag_examples",
                 graph_path: str | None = None,
                 alpha: float = 0.6,
                 edge_threshold: float = 0.40,
                 device: str = "cuda:0"):

        self.persist_dir = persist_directory
        self.collection_name = collection_name
        self.alpha = alpha
        self.edge_threshold = edge_threshold
        self.device = device

        
        self.graph_path = graph_path or os.path.join(persist_directory,
                                                      "knowledge_graph.pkl")

     
        self.chroma_client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

       
        self.graph = nx.Graph()

        self._parser = DMRSTParserWrapper(device=device)

        self._edu_graphs: Dict[str, np.ndarray] = {}

        if os.path.exists(self.graph_path):
            self._load_graph()

        print(f"✓ RAGVectorDB initialized (Spectral Similarity)")
        print(f"  ChromaDB: {persist_directory} / {collection_name}")
        print(f"  α={alpha}  edge_threshold={edge_threshold}")


    def _save_graph(self):
        os.makedirs(os.path.dirname(self.graph_path), exist_ok=True)
        data = {
            "graph": self.graph,
            "edu_graphs": self._edu_graphs,
        }
        with open(self.graph_path, "wb") as f:
            pickle.dump(data, f)

    def _load_graph(self):
        with open(self.graph_path, "rb") as f:
            data = pickle.load(f)
        self.graph = data["graph"]
        self._edu_graphs = data.get("edu_graphs", {})
        print(f"  ✓ Loaded graph: {self.graph.number_of_nodes()} nodes, "
              f"{self.graph.number_of_edges()} edges")


    def load_json_data(self, file_path: str) -> List[Dict]:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def add_examples(self, examples: List[Dict], batch_size: int = 100):

        print(f"\n{'='*70}")
        print(f"RAG: Adding {len(examples)} examples")
        print(f"{'='*70}")

        t0 = time.time()

        # ---- Phase 1: ChromaDB ----
        print("\nPhase 1/3: Storing paragraphs in ChromaDB …")
        docs, metas, ids = [], [], []
        for ex in tqdm(examples, desc="  └─ Preparing", unit="ex"):
            docs.append(ex["paragraph"])
            metas.append({
                "id": ex["id"],
                "full_data": json.dumps(ex),
                "num_components": len(ex.get("components", [])),
                "num_relations": len(ex.get("relations", [])),
            })
            ids.append(ex["id"])

        # Add in batches
        for i in range(0, len(docs), batch_size):
            self.collection.add(
                documents=docs[i:i+batch_size],
                metadatas=metas[i:i+batch_size],
                ids=ids[i:i+batch_size],
            )
        print(f"  ✓ ChromaDB: {self.collection.count()} docs indexed")

        # ---- Phase 2: DMRST parsing ----
        print("\nPhase 2/3: Building EDU discourse graphs (DMRST parser) …")
        self._parser.load()                       # lazy load
        paragraphs = [ex["paragraph"] for ex in examples]
        edu_graphs = self._parser.build_edu_graphs_batch(paragraphs)

        for ex, eg in zip(examples, edu_graphs):
            if eg is not None:
                self._edu_graphs[ex["id"]] = eg

        n_parsed = sum(1 for g in edu_graphs if g is not None)
        print(f"  ✓ Parsed {n_parsed}/{len(examples)} paragraphs")

        # ---- Phase 3: Knowledge graph ----
        print("\nPhase 3/3: Building knowledge graph (Spectral Similarity) …")

        # Add nodes
        for ex, eg in zip(examples, edu_graphs):
            comp_types = [c["type"] for c in ex.get("components", [])]
            rel_types  = [r["type"] for r in ex.get("relations", [])]
            self.graph.add_node(
                ex["id"],
                num_components=len(comp_types),
                num_relations=len(rel_types),
                comp_types=comp_types,
                rel_types=rel_types,
                n_edu=eg.shape[1] if eg is not None else 0,
            )

        # Add edges based on spectral discourse-graph similarity
        node_ids = [ex["id"] for ex in examples]
        n_edges = 0
        print("  Computing spectral similarity & adding edges …")
        for i in tqdm(range(len(node_ids)), desc="  └─ Edges", unit="node"):
            g_i = self._edu_graphs.get(node_ids[i])
            if g_i is None:
                continue
            for j in range(i + 1, len(node_ids)):
                g_j = self._edu_graphs.get(node_ids[j])
                if g_j is None:
                    continue
                sim = discourse_graph_similarity(g_i, g_j)
                if sim >= self.edge_threshold:
                    self.graph.add_edge(node_ids[i], node_ids[j],
                                        weight=sim)
                    n_edges += 1

        print(f"  ✓ Graph: {self.graph.number_of_nodes()} nodes, "
              f"{n_edges} edges (threshold={self.edge_threshold})")

        # Save
        self._save_graph()

        elapsed = time.time() - t0
        print(f"\n{'='*70}")
        print(f"✅ RAG build complete in {elapsed:.1f}s")
        print(f"{'='*70}\n")

    # ------------------------------------------------------------------
    # Query: hybrid retrieval
    # ------------------------------------------------------------------
    def query_rag(self,
                        query_paragraph: str,
                        n_results: int = 5,
                        k_vector: int = 10) -> List[Dict]:
        """
        Hybrid retrieval:
          1) ChromaDB vector search → top k_vector candidates
          2) For each candidate, expand to 1-hop graph neighbours
          3) Score all candidates:  α·semantic + (1-α)·spectral_sim
          4) Return top n_results
        """
        # --- Step 1: Vector search ---
        results = self.collection.query(
            query_texts=[query_paragraph],
            n_results=min(k_vector, self.collection.count()),
        )
        if not results["metadatas"] or not results["metadatas"][0]:
            return []

        # Collect candidates with their semantic scores
        candidates: Dict[str, Dict] = {}   # id → {example, semantic_score}
        for meta, dist in zip(results["metadatas"][0],
                              results["distances"][0]):
            eid = meta["id"]
            semantic_score = 1.0 - dist   # cosine distance → similarity
            candidates[eid] = {
                "example": json.loads(meta["full_data"]),
                "semantic_score": max(0, semantic_score),
            }

        # --- Step 2: Graph expansion (1-hop neighbours) ---
        seed_ids = list(candidates.keys())
        for sid in seed_ids:
            if sid not in self.graph:
                continue
            for nbr in self.graph.neighbors(sid):
                if nbr not in candidates:
                    # Fetch example from ChromaDB
                    try:
                        res = self.collection.get(ids=[nbr],
                                                   include=["metadatas"])
                        if res["metadatas"]:
                            meta = res["metadatas"][0]
                            candidates[nbr] = {
                                "example": json.loads(meta["full_data"]),
                                "semantic_score": 0.0,
                            }
                    except Exception:
                        pass

        # --- Step 3: Spectral discourse-graph similarity scoring ---
        # Parse query paragraph with DMRST (lazy load)
        if not self._parser._loaded:
            try:
                self._parser.load()
            except Exception as e:
                import traceback
                print(f"Error loading DMRST parser: {e}")
                traceback.print_exc()
                
        query_edu_graph = None
        if self._parser._loaded:
            query_edu_graph = self._parser.build_edu_graph(query_paragraph)

        scored = []
        for eid, cand in candidates.items():
            sem = cand["semantic_score"]
            disc = 0.0
            if query_edu_graph is not None:
                stored = self._edu_graphs.get(eid)
                disc = discourse_graph_similarity(query_edu_graph, stored)
            combined = self.alpha * sem + (1 - self.alpha) * disc
            scored.append((combined, sem, disc, cand["example"]))

        scored.sort(key=lambda x: x[0], reverse=True)

        # --- Step 4: Return top-N ---
        results_out = []
        for combo, sem, disc, ex in scored[:n_results]:
            ex_copy = dict(ex)
            ex_copy["_rag_score"] = round(combo, 4)
            ex_copy["_semantic_score"] = round(sem, 4)
            ex_copy["_discourse_score"] = round(disc, 4)
            results_out.append(ex_copy)

        return results_out

  
    def query_similar_examples(self, query_paragraph: str,
                                n_results: int = 5) -> List[Dict]:
      
        return self.query_rag(query_paragraph, n_results=n_results)

    def get_collection_stats(self) -> Dict[str, Any]:
        return {
            "total_examples": self.collection.count(),
            "collection_name": self.collection.name,
            "graph_nodes": self.graph.number_of_nodes(),
            "graph_edges": self.graph.number_of_edges(),
        }

    def clear_collection(self):
        self.chroma_client.delete_collection(self.collection_name)
        self.graph.clear()
        self._edu_graphs.clear()
        if os.path.exists(self.graph_path):
            os.remove(self.graph_path)
        print(f"✓ Collection and graph cleared")



def build_rag_db(train_path: str, dev_path: str,
                       persist_dir: str = "./argument_mining_rag_db",
                       collection_name: str = "rag_examples"):
    print("=" * 70)
    print("Building RAG Database (Spectral Graph Similarity)")
    print("=" * 70)

    db = RAGVectorDB(persist_directory=persist_dir,
                          collection_name=collection_name)

    train_data = db.load_json_data(train_path)
    print(f"\n📂 Loaded {len(train_data)} training examples")

    dev_data = db.load_json_data(dev_path)
    print(f"📂 Loaded {len(dev_data)} dev examples")

    all_data = train_data + dev_data
    print(f"📊 Total: {len(all_data)} examples to index\n")

    db.add_examples(all_data)

    stats = db.get_collection_stats()
    print(f"\nDatabase Statistics:")
    print(f"  Indexed examples : {stats['total_examples']}")
    print(f"  Graph nodes      : {stats['graph_nodes']}")
    print(f"  Graph edges      : {stats['graph_edges']}")
    print(f"  Storage          : {os.path.abspath(persist_dir)}")

    # Quick test
    print("\n🔍 Testing RAG retrieval …")
    test_para = all_data[0]["paragraph"]
    hits = db.query_rag(test_para, n_results=3)
    print(f"  Query: {all_data[0]['id']}")
    for i, h in enumerate(hits, 1):
        print(f"  {i}. {h['id']}  score={h['_rag_score']:.4f}  "
              f"(sem={h['_semantic_score']:.4f}  "
              f"disc={h['_discourse_score']:.4f})")

    print("\n✅ RAG database ready!")
    return db


if __name__ == "__main__":
    TRAIN_PATH = "/workspace/ashish98/ashish_ug/ayush/TANL/discourse_graph/datasets/aaec_para/aaec_para_train.json"
    DEV_PATH   = "/workspace/ashish98/ashish_ug/ayush/TANL/discourse_graph/datasets/aaec_para/aaec_para_dev.json"

    build_rag_db(
        train_path=TRAIN_PATH,
        dev_path=DEV_PATH,
        persist_dir="./argument_mining_rag_db",
        collection_name="rag_examples",
    )
