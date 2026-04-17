# Agentic Argument Mining Pipeline

An advanced, multi-agent pipeline for Argument Mining powered by Retrieval-Augmented Generation (RAG) and Spectral Graph Similarity. This repository implements an autonomous system to extract argumentative components and their relations from paragraphs using LLMs, iteratively reviewed for logical consistency.

## Overview

Traditional argument mining relies heavily on supervised learning or zero-shot LLM prompts, which often fail to capture complex discourse structures. This codebase proposes an **Agentic Approach** utilizing a trio of specialized agents (Component Extraction, Relation Extraction, and a Critic) orchestrated to iteratively refine the argument graph until logical consistency is achieved. 

To improve the in-context learning of the LLM agents, a novel **Structural RAG** system is employed. It retrieves $N$-shot examples using a hybrid of semantic similarity (ChromaDB) and structural discourse similarity (DMRST parsing + Spectral Graph Similarity), ensuring the agents see examples with similar rhetorical structures.

##  Key Features

- **Multi-Agent Orchestration**: Specialized agents for extracting components, finding relations, and reviewing the logical flow.
- **Structural RAG Retrieval**: Uses ChromaDB for semantic search combined with a NetworkX-based Discourse Knowledge Graph for hybrid retrieval.
- **Spectral Graph Similarity**: Employs an order-invariant spectral fingerprinting technique to match discourse structures (RST trees) between the query and training examples.
- **Self-Refining Loop**: The `ReviewerAgent` analyzes the generated argument graph and provides feedback to the extractor agents to correct logical fallacies up to a maximum number of iterations.
- **Comprehensive Evaluation**: Built-in evaluation loop tracking exact and lenient ACI (Argument Component Identification), ACC (Argument Component Classification), ARI (Argument Relation Identification), and ARC (Argument Relation Classification).

## Architecture

### 1. The Multi-Agent System (`agents.py`)
- **`ComponentAgent`**: Identifies spans and classifies them into `MajorClaim`, `Claim`, or `Premise`, along with their stance (For/Against).
- **`RelationAgent`**: Connects the extracted components with directed relations (`supports` or `attacks`).
- **`ReviewerAgent`**: The "Critic" that examines the complete argument graph for logical consistency (e.g., ensuring a Premise actually supports the Claim it points to, and that the tree is complete). Provides detailed feedback for the next iteration.
- **`ArgumentMiningOrchestrator`**: Manages the state (`ArgumentState`) and routes it through the agents iteratively until the Reviewer approves it or the iteration limit is reached.

### 2. The Hybrid RAG Database (`vectordb.py`)
- The pipeline utilizes a local RAG database built on ChromaDB and NetworkX to supply the agents with the best possible $N$-shot examples.
- **DMRST Parsing**: Sentences are parsed into Elementary Discourse Units (EDUs) to build a multi-channel discourse graph.
- **Hybrid Scoring**: Combines Semantic Score (Cosine distance from ChromaDB) with Discourse Score (Spectral similarity between EDU graphs) using an $\alpha$ weight parameter.

## Setup and Installation

### Prerequisites
- Python 3.9+
- Local LLM server (default expects Ollama running on `http://localhost:11434` with model `gpt-oss:20b`)
- [DMRST Parser](https://github.com/seq-to-mind/DMRST_Parser) (Requires XLM-RoBERTa and model checkpoints, paths need to be updated in `vectordb.py`).

### Dependencies
Install the required packages:
```bash
pip install openai tqdm numpy torch chromadb networkx transformers
```

##  Usage

### 1. Build the RAG Database
Before running the main pipeline, generate the hybrid Vector DB containing your training examples and their parsed discourse graphs.

```bash
python vectordb.py
```
*Note: Ensure `TRAIN_PATH` and `DEV_PATH` in `vectordb.py` point to your valid JSON datasets.*

### 2. Run the Agentic Pipeline
Once the RAG database is initialized, run the orchestrator script to process your test examples:

```bash
python main.py
```
This will:
- Load the test dataset.
- Initialize the Multi-Agent Orchestrator and OpenAI client (pointing to local Ollama).
- Iteratively process paragraphs, retrieving custom $N$-shot examples for each.
- Calculate metrics (ACI, ACC, ARI, ARC) continuously.
- Save the results into `aaec_spectral_rag_output.json` and a detailed execution log into `spectral_rag_log.txt`.

## Evaluation Metrics

The script evaluates the generated argument graphs against ground truth across four dimensions, providing both Exact (E) and Lenient (L) scores:
- **ACI (Argument Component Identification)**: Measures if the span of the component is correctly identified.
- **ACC (Argument Component Classification)**: Measures if both the span and the component type (Claim/Premise) match.
- **ARI (Argument Relation Identification)**: Measures if the directed link between a head span and tail span is correctly identified.
- **ARC (Argument Relation Classification)**: Measures if the link span and relation type (supports/attacks) are correct.

---

