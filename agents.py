import json
import random
import os
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from openai import OpenAI


@dataclass
class ArgumentComponent:
    type: str  # MajorClaim, Claim, Premise
    start: int
    end: int
    span: str
    stance: Optional[str] = None
    confidence: float = 1.0

@dataclass
class ArgumentRelation:
    type: str  
    head: int  
    tail: int  
    confidence: float = 1.0

@dataclass
class ArgumentState:
    id: str
    paragraph: str
    components: List[ArgumentComponent] = field(default_factory=list)
    relations: List[ArgumentRelation] = field(default_factory=list)
    agent_logs: List[Dict[str, Any]] = field(default_factory=list)
    
   
    feedback_history: List[str] = field(default_factory=list)
    iteration: int = 0
    is_complete: bool = False
    
    def add_log(self, agent_name: str, action: str, output: Any, reasoning: str = ""):
        self.agent_logs.append({
            "iteration": self.iteration,
            "agent": agent_name,
            "action": action,
            "output": output,
            "reasoning": reasoning
        })

class BaseAgent:
    
    def __init__(self, client: OpenAI, model: str, n_shot: int, train_data: List[Dict]):
        self.client = client
        self.model = model
        self.n_shot = n_shot
        self.train_data = train_data
        self.name = self.__class__.__name__
        
        # --- RAG integration ---
        try:
            from vectordb import RAGVectorDB
            
            self.vector_db = RAGVectorDB(
                persist_directory="./argument_mining_rag_db", 
                collection_name="rag_examples"
            )
            print(f"✓ {self.name} initialized with RAG.")
        except (ImportError, Exception) as e:
            print(f"Warning: Falling back to random selection ({e})")
            self.vector_db = None
    
    def select_examples(self, state: ArgumentState) -> List[Dict]:
        if self.vector_db:
            try:
            
                similar = self.vector_db.query_rag(
                    query_paragraph=state.paragraph,
                    n_results=self.n_shot + 2
                )
                available = [ex for ex in similar if ex['id'] != state.id]
                if available:
                    return available[:self.n_shot]
            except Exception as e:
                print(f"RAG search error: {e}")

        available = [ex for ex in self.train_data if ex['id'] != state.id]
        if len(available) <= self.n_shot:
            return available
        return random.sample(available, self.n_shot)
    
    def call_llm(self, prompt: str) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"[LLM ERROR] {str(e)}")
            return f"ERROR: {str(e)}"

    def parse_json_response(self, response: str) -> Any:
        try:
            response = response.strip()
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0].strip()
            elif "```" in response:
                response = response.split("```")[1].split("```")[0].strip()
            return json.loads(response)
        except Exception as e:
            print(f"[{self.name}] JSON Parsing Error: {e} | Raw response: {repr(response)[:200]}")
            return None

class ComponentAgent(BaseAgent):
    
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
        prompt = "Task: Identify and classify all argument components in the given paragraph.\n\n"
        prompt += "Instructions:\n"
        prompt += "- Component Types:\n"
        prompt += "  * MajorClaim: The main thesis/position of the argument.\n"
        prompt += "  * Claim: Sub-claims supporting or opposing the major claim.\n"
        prompt += "  * Premise: Evidence or reasoning supporting the claims.\n"
        prompt += "- For Claims, also identify stance: 'For' or 'Against' the MajorClaim.\n"
        prompt += "- Each component should be a complete argumentative statement.\n"
        prompt += "- Return ONLY a valid JSON list of objects with: span, start, end, type, stance.\n"
        
        if state.feedback_history:
            prompt += "\n### REFINEMENT REQUIRED ###\n"
            prompt += f"The previous output had these issues: {state.feedback_history[-1]}\n"
            prompt += "Please correct the spans or types based on this feedback.\n"

        for i, ex in enumerate(examples, 1):
            prompt += f"\nExample {i}:\nParagraph: {ex['paragraph']}\n"
            prompt += f"Output: {json.dumps([{'span': c['span'], 'start': c['start'], 'end': c['end'], 'type': c['type'], 'stance': c.get('stance')} for c in ex['components']])}\n"
        
        prompt += f"\nCurrent Paragraph: {state.paragraph}\nOutput (JSON only):"
        return prompt

class RelationAgent(BaseAgent):
    def process(self, state: ArgumentState) -> ArgumentState:
        if not state.components:
            return state
            
        examples = self.select_examples(state)
        prompt = self._build_prompt(state, examples)
        response = self.call_llm(prompt)
        data = self.parse_json_response(response)
        
        if data:
            state.relations = [ArgumentRelation(
                type=r.get('type', 'supports'),
                head=r.get('head'),
                tail=r.get('tail')
            ) for r in data]
            state.add_log(self.name, "extract_relations", f"Found {len(state.relations)} relations", response[:200])
        return state

    def _build_prompt(self, state: ArgumentState, examples: List[Dict]) -> str:
        prompt = "Task: Identify argumentative relations between the provided numbered components.\n\n"
        prompt += "Instructions:\n"
        prompt += "- Relation Types:\n"
        prompt += "  * supports: head component provides evidence or reasoning for the tail component.\n"
        prompt += "  * attacks: head component contradicts or argues against the tail component.\n"
        prompt += "- Return ONLY a valid JSON list: [{\"head\": source_idx, \"tail\": target_idx, \"type\": \"supports\"}]\n"
        prompt += "- The head is the supporting/attacking component, and the tail is the target component it impacts.\n"
        
        if state.feedback_history:
            prompt += f"\n### REFINEMENT REQUIRED ###\n"
            prompt += f"Note: Reviewer suggested: {state.feedback_history[-1]}\n"
            prompt += "Please correct the relations based on this feedback.\n"

        for i, ex in enumerate(examples, 1):
            prompt += f"\nExample {i} Components:\n"
            for j, c in enumerate(ex['components']): prompt += f"[{j}] ({c.get('type', 'Unknown')}) {c['span']}\n"
            prompt += f"Relations: {json.dumps([{'head': r['head'], 'tail': r['tail'], 'type': r['type']} for r in ex['relations']])}\n"
        
        prompt += f"\nCurrent Paragraph: {state.paragraph}\nComponents:\n"
        for i, c in enumerate(state.components):
            prompt += f"[{i}] ({c.type}) {c.span}\n"
        prompt += "Relations (JSON only):"
        return prompt

class ReviewerAgent(BaseAgent):
    """The 'Critic': Examines the whole graph and provides feedback for re-processing"""
    
    def process(self, state: ArgumentState) -> ArgumentState:
        prompt = "Task: Review the argument mining structural output for logical consistency and completeness.\n"
        prompt += "Instructions:\n"
        prompt += "- Check if Premises logically support or attack the Claims they point to.\n"
        prompt += "- Verify whether the MajorClaim correctly represents the central position.\n"
        prompt += "- Ensure there are no obvious missing argumentative components in the text.\n"
        prompt += "- Ensure the relations are directed correctly (e.g., Premise -> Claim, Claim -> MajorClaim).\n"
        prompt += f"\nParagraph: {state.paragraph}\n\nComponents:\n"
        for i, c in enumerate(state.components):
            prompt += f"[{i}] {c.type}: {c.span}\n"
        prompt += "\nRelations:\n"
        for r in state.relations:
            prompt += f"[{r.head}] --{r.type}--> [{r.tail}]\n"
            
        prompt += "\nReturn ONLY a valid JSON object: {\"is_valid\": bool, \"feedback\": \"detailed string description of errors, or empty if valid\"}"
        
        response = self.call_llm(prompt)
        data = self.parse_json_response(response)
        
        if data:
            state.is_complete = data.get("is_valid", False)
            if not state.is_complete:
                state.feedback_history.append(data.get("feedback", "Generic logic error"))
            state.add_log(self.name, "review_logic", f"Valid: {state.is_complete}", data.get("feedback"))
        
        return state

class ArgumentMiningOrchestrator:
    
    def __init__(self, client: OpenAI, model: str, n_shot: int, train_data: List[Dict]):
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
