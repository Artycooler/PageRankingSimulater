import json
import re

class ToolRegistry:
    def __init__(self):
        self.tools = {}

    def register(self, name, description, func):
        self.tools[name] = {
            "description": description,
            "func": func
        }

    def execute(self, name, **kwargs):
        if name in self.tools:
            try:
                # Need to parse kwargs if they are passed as a dict
                return str(self.tools[name]["func"](**kwargs))
            except Exception as e:
                return f"Error executing {name}: {str(e)}"
        return f"Tool {name} not found."

    def get_tool_descriptions(self):
        desc = []
        for name, info in self.tools.items():
            desc.append(f"- {name}: {info['description']}")
        return "\n".join(desc)


class ReActAgent:
    """
    A from-scratch ReAct (Reasoning and Acting) LLM Agent.
    It takes an LLM client/function and a ToolRegistry.
    """
    def __init__(self, llm_generate_func, registry: ToolRegistry):
        self.llm_generate = llm_generate_func
        self.registry = registry
        
        self.system_prompt = f"""You are an intelligent AI assistant integrated into a PageRank Graph Simulator.
You can answer user questions about the network graph, node features, machine learning approximations, and PageRank scores.

You have access to the following tools:
{self.registry.get_tool_descriptions()}

To use a tool, use the following exact format:
Thought: <your reasoning about what tool to use and why>
Action: <the name of the tool, matching one of the tools above exactly>
Action Input: <a valid JSON object representing the kwargs for the function, e.g. {{"node_id": 5}}>

After the tool is executed, you will receive an "Observation: <result>".
Wait for the Observation. If you have the answer, output:
Final Answer: <your final answer to the user>

If you do NOT need a tool, just output:
Final Answer: <your final answer>
"""

    def run(self, user_message, max_iterations=5):
        prompt = self.system_prompt + f"\n\nUser: {user_message}\n"
        
        for i in range(max_iterations):
            # Ask LLM for the next step
            response_text = self.llm_generate(prompt)
            prompt += response_text + "\n"
            
            # Check for Final Answer
            if "Final Answer:" in response_text:
                return response_text.split("Final Answer:")[-1].strip()
                
            # Parse Action and Action Input
            action_match = re.search(r"Action:\s*(.*?)\n", response_text)
            action_input_match = re.search(r"Action Input:\s*(.*)", response_text, re.DOTALL)
            
            if action_match and action_input_match:
                action_name = action_match.group(1).strip()
                action_input_str = action_input_match.group(1).strip()
                
                # Cleanup action input if llm added extra text or codeblocks
                action_input_str = re.sub(r"^```json|```$", "", action_input_str).strip()
                
                try:
                    action_input = json.loads(action_input_str)
                    observation = self.registry.execute(action_name, **action_input)
                except json.JSONDecodeError:
                    observation = f"Error: Invalid JSON provided in Action Input. Please make sure it is a valid JSON dictionary."
                
                prompt += f"Observation: {observation}\n"
            else:
                # LLM didn't format correctly, guide it back
                prompt += "Observation: Format Error. Please use 'Action:' and 'Action Input:' or provide a 'Final Answer:'.\n"
                
        return "Error: Agent reached maximum iterations without finding a final answer."

