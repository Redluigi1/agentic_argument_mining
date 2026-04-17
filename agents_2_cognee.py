import json
import random
import os
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from openai import OpenAI

# These dataclasses must remain exactly as you defined them
@dataclass
class ArgumentComponent:
    """Represents an argument component with potential feedback for refinement"""
    type: str  # MajorClaim, Claim, Premise
    start: int
    end: int
    span: str
    stance: Optional[str] = None
    confidence: float = 1.0

@dataclass
class ArgumentRelation:
    """Represents a relation between components"""
    type: str  # supports, attacks
    head: int  # index of source component
    tail: int  # index of target component
    confidence: float = 1.0

@dataclass
class ArgumentState:
    """Maintains the state with iteration tracking and feedback loops"""
    id: str
    paragraph: str
    components: List[ArgumentComponent] = field(default_factory=list)
    relations: List[ArgumentRelation] = field(default_factory=list)
    agent_logs: List[Dict[str, Any]] = field(default_factory=list)
    
    # Feedback mechanism for agentic loops
    feedback_history: List[str] = field(default_factory=list)
    iteration: int = 0
    is_complete: bool = False
    
    def add_log(self, agent_name: str, action: str, output: Any, reasoning: str = ""):
        """Add a log entry for agent actions"""
        self.agent_logs.append({
            "iteration": self.iteration,
            "agent": agent_name,
            "action": action,
            "output": output,
            "reasoning": reasoning
        })

class BaseAgent:
    """Base class for all agents updated with Cognee GraphRAG integration"""
    
    def __init__(self, client: OpenAI, model: str, n_shot: int, train_data: List[Dict]):
        self.client = client
        self.model = model
        self.n_shot = n_shot
        self.train_data = train_data
        self.name = self.__class__.__name__
        
        # --- COGNEE GRAPHRAG IMPORT ---
        try:
            # Imports the Cognee GraphRAG class from vectordb_cognee.py
            from vectordb_cognee import ArgumentMiningCogneeDB
            
            self.vector_db = ArgumentMiningCogneeDB(
                dataset_name="argument_examples"
            )
            print(f"✓ {self.name} initialized with Cognee GraphRAG similarity search.")
        except (ImportError, Exception) as e:
            # Fallback if vectordb_cognee.py is missing or Cognee isn't set up
            print(f"Warning: Falling back to random selection ({e})")
            self.vector_db = None
    
    def select_examples(self, state: ArgumentState) -> List[Dict]:
        """Select n-shot examples using semantic similarity or random fallback"""
        if self.vector_db:
            try:
                # Find most similar paragraphs using Cognee GraphRAG
                similar = self.vector_db.query_similar_examples(
                    query_paragraph=state.paragraph,
                    n_results=self.n_shot + 2
                )
                # Exclude current item to avoid leakage
                available = [ex for ex in similar if ex['id'] != state.id]
                if available:
                    return available[:self.n_shot]
            except Exception as e:
                print(f"Cognee GraphRAG search error: {e}")

        # Standard random fallback
        available = [ex for ex in self.train_data if ex['id'] != state.id]
        if len(available) <= self.n_shot:
            return available
        return random.sample(available, self.n_shot)
    
    def call_llm(self, prompt: str) -> str:
        """Call the LLM with error handling and consistent temperature"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"ERROR: {str(e)}"

    def parse_json_response(self, response: str) -> Any:
        """Robustly extract JSON from LLM markdown responses"""
        try:
            response = response.strip()
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0].strip()
            elif "```" in response:
                response = response.split("```")[1].split("```")[0].strip()
            return json.loads(response)
        except Exception as e:
            print(f"[{self.name}] JSON Parsing Error: {e}")
            return None

class ComponentAgent(BaseAgent):
    """Refined Agent: Identifies and Classifies components in one logical context"""
    
    def process(self, state: ArgumentState) -> ArgumentState:
        examples = self.select_examples(state)
        prompt = self._build_prompt(state, examples)
        response = self.call_llm(prompt)
        data = self.parse_json_response(response)
        
        if data:
            new_components = []
            for item in data:
                new_components.append(ArgumentComponent(
                    type=item.get('type', 'Unknown'),
                    start=item.get('start', 0),
                    end=item.get('end', 0),
                    span=item.get('span', ''),
                    stance=item.get('stance')
                ))
            state.components = new_components
            state.add_log(self.name, "extract_components", f"Found {len(new_components)} components", response[:200])
        return state

    def _build_prompt(self, state: ArgumentState, examples: List[Dict]) -> str:
        prompt = "Task: Identify and classify argument components (MajorClaim, Claim, Premise).\n"
        prompt += "Instructions:\n- Return a JSON list of objects with: span, start, end, type, stance.\n"
        
        if state.feedback_history:
            prompt += "\n### REFINEMENT REQUIRED ###\n"
            prompt += f"The previous output had these issues: {state.feedback_history[-1]}\n"
            prompt += "Please correct the spans or types based on this feedback.\n"

        for i, ex in enumerate(examples, 1):
            prompt += f"\nExample {i}:\nParagraph: {ex['paragraph']}\n"
            prompt += f"Output: {json.dumps([{'span': c['span'], 'type': c['type']} for c in ex['components']])}\n"
        
        prompt += f"\nCurrent Paragraph: {state.paragraph}\nOutput (JSON only):"
        return prompt

class RelationAgent(BaseAgent):
    """Refined Agent: Identifies and Classifies relations based on current components"""
    
    def process(self, state: ArgumentState) -> ArgumentState:
        if not state.components:
            return state
            
        examples = self.select_examples(state)
        prompt = self._build_prompt(state, examples)
        response = self.call_llm(prompt)
        data = self.parse_json_response(response)
        
        if data:
            # FIXED: Removed 'head_idx' to strictly follow your ArgumentRelation dataclass
            state.relations = [ArgumentRelation(
                type=r.get('type', 'supports'),
                head=r.get('head'),
                tail=r.get('tail')
            ) for r in data]
            state.add_log(self.name, "extract_relations", f"Found {len(state.relations)} relations", response[:200])
        return state

    def _build_prompt(self, state: ArgumentState, examples: List[Dict]) -> str:
        prompt = "Task: Identify 'supports' or 'attacks' relations between numbered components.\n"
        prompt += "Return JSON: [{\"head\": idx, \"tail\": idx, \"type\": \"supports\"}]\n"
        
        if state.feedback_history:
            prompt += f"\nNote: Reviewer suggested: {state.feedback_history[-1]}\n"

        for i, ex in enumerate(examples, 1):
            prompt += f"\nExample {i} Components:\n"
            for j, c in enumerate(ex['components']): prompt += f"[{j}] {c['span']}\n"
            prompt += f"Relations: {json.dumps([{'head': r['head'], 'tail': r['tail'], 'type': r['type']} for r in ex['relations']])}\n"
        
        prompt += f"\nCurrent Paragraph: {state.paragraph}\nComponents:\n"
        for i, c in enumerate(state.components):
            prompt += f"[{i}] ({c.type}) {c.span}\n"
        prompt += "Relations (JSON only):"
        return prompt

class ReviewerAgent(BaseAgent):
    """The 'Critic': Examines the whole graph and provides feedback for re-processing"""
    
    def process(self, state: ArgumentState) -> ArgumentState:
        prompt = "Task: Review the argument mining output for logical errors.\n"
        prompt += f"Paragraph: {state.paragraph}\n\nComponents:\n"
        for i, c in enumerate(state.components):
            prompt += f"[{i}] {c.type}: {c.span}\n"
        prompt += "\nRelations:\n"
        for r in state.relations:
            prompt += f"[{r.head}] --{r.type}--> [{r.tail}]\n"
            
        prompt += "\nCheck for:\n1. Logic: Do premises actually support the claims they point to?\n"
        prompt += "3. Completeness: Are there missing components?\n"
        prompt += "\nReturn JSON: {\"is_valid\": bool, \"feedback\": \"string description of errors\"}"
        
        response = self.call_llm(prompt)
        data = self.parse_json_response(response)
        
        if data:
            state.is_complete = data.get("is_valid", False)
            if not state.is_complete:
                state.feedback_history.append(data.get("feedback", "Generic logic error"))
            state.add_log(self.name, "review_logic", f"Valid: {state.is_complete}", data.get("feedback"))
        
        return state

class ArgumentMiningOrchestrator:
    """Orchestrator that remains compatible with your existing main.py call signature"""
    
    def __init__(self, client: OpenAI, model: str, n_shot: int, train_data: List[Dict]):
        # The agents now handle the Cognee GraphRAG logic internally
        self.comp_agent = ComponentAgent(client, model, n_shot, train_data)
        self.rel_agent = RelationAgent(client, model, n_shot, train_data)
        self.reviewer = ReviewerAgent(client, model, n_shot, train_data)
        self.max_iterations = 3

    def process(self, example: Dict) -> ArgumentState:
        state = ArgumentState(id=example['id'], paragraph=example['paragraph'])
        
        while state.iteration < self.max_iterations:
            state = self.comp_agent.process(state)
            state = self.rel_agent.process(state)
            state = self.reviewer.process(state)
            
            if state.is_complete:
                break
            
            state.iteration += 1
            print(f"-> Iteration {state.iteration} for {state.id}: Refining based on feedback...")
            
        return state
