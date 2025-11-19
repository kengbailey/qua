from cua import ComputerUseAgent
import os

def verify_config():
    print("Verifying configuration loading...")
    
    # Initialize agent (should load from env)
    agent = ComputerUseAgent()
    
    print(f"Planner API Key: {'*' * 5 if agent.planner_client.api_key else 'None'}")
    print(f"Planner Base URL: {agent.planner_client.base_url}")
    print(f"Planner Model: {agent.planner_model}")
    
    print(f"Grounder API Key: {'*' * 5 if agent.grounder_client.api_key else 'None'}")
    print(f"Grounder Base URL: {agent.grounder_client.base_url}")
    print(f"Grounder Model: {agent.grounder_model}")
    
    # Check if values match .env (basic check)
    assert agent.planner_model == "qwen3-vl-30b-think"
    assert agent.grounder_model == "gelato-30b"
    
    print("\nConfiguration verification successful!")

if __name__ == "__main__":
    verify_config()
