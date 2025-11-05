# computer_use_agent.py

"""
Simple Computer-Use Agent
Claude Sonnet 4.5 + Gelato-30B-A3B (both via OpenAI-compatible endpoints)
"""

# ============================================
# STEP 1: DEPENDENCIES
# ============================================
# pip install openai pillow pyautogui base64

from openai import OpenAI
import pyautogui
from PIL import Image
import io
import re
import base64


# ============================================
# STEP 2: INITIALIZE CLIENTS
# ============================================

class ComputerUseAgent:
    def __init__(
        self,
        claude_api_key,
        gelato_api_key,
        gelato_base_url,
        claude_base_url,
    ):
        # Claude client (via Anthropic's OpenAI-compatible API)
        self.claude_client = OpenAI(
            api_key=claude_api_key,
            base_url=claude_base_url
        )
        
        # Gelato client (via your inference endpoint)
        self.gelato_client = OpenAI(
            api_key=gelato_api_key,
            base_url=gelato_base_url
        )
        
        # Model names
        # self.claude_model = "anthropic/claude-sonnet-4.5"
        self.claude_model = "qwen3-vl-30b-think"
        self.gelato_model = "gelato-30b"
        
        # Get screen dimensions
        self.screen_width, self.screen_height = pyautogui.size()

        # Initialize action history
        self.history = []


# ============================================
# STEP 3: PLANNER (Claude via OpenAI API)
# ============================================
    
    # TODO: Add a system message to the planner
    def plan_action(self, task, screenshot_base64, history=None):
        """
        Claude decides WHAT to do next
        Returns: action instruction (e.g., "Click the new tab button")
        """
        # Build history context if available
        history_text = ""
        if history:
            # Limit to last 5 steps to prevent prompt bloat
            recent_history = history[-5:]
            history_text = "\n\nPrevious actions taken:\n"
            for entry in recent_history:
                history_text += f"{entry['step']}. {entry['action']} → {entry['result']}\n"
        
        response = self.claude_client.chat.completions.create(
            model=self.claude_model,
            max_tokens=1024,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{screenshot_base64}"
                        }
                    },
                    {
                        "type": "text",
                        "text": f"""Task: {task}
{history_text}
What is the next action to take? Respond with a single, specific and detailed instruction. 
Format: "Click the [element name]" or "Type '[text]'" or "DONE"

Examples:
- "Click the new tab button"
- "Click the address bar"
- "Type 'example.com'"
- "DONE"
"""
                    }
                ]
            }]
        )
        
        return response.choices[0].message.content.strip()


# ============================================
# STEP 4: GROUNDER (Gelato via OpenAI API)
# ============================================
    # TODO: separate system prompt for ground element. Simplify prompt
    def ground_element(self, screenshot_base64, instruction):
        """
        Gelato finds WHERE the element is
        Returns: (x, y) in screen coordinates
        """
        # Prepare the grounding prompt
        prompt = f"""You are an expert UI element locator.
Given a GUI image and a user's element description, provide the coordinates of the specified element as a single (x,y) point.
The image resolution is height {self.screen_height} and width {self.screen_width}.
For elements with area, return the center point.
Output the coordinate pair exactly: (x,y)

Element to locate: {instruction}"""
        
        response = self.gelato_client.chat.completions.create(
            model=self.gelato_model,
            max_tokens=128,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{screenshot_base64}"
                        }
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }]
        )
        
        output_text = response.choices[0].message.content
        
        # Extract coordinates (normalized 0-1000)
        norm_x, norm_y = self._extract_coords(output_text)
        
        # Convert to screen coordinates
        screen_x = int((norm_x * self.screen_width) / 1000)
        screen_y = int((norm_y * self.screen_height) / 1000)
        
        return screen_x, screen_y
    
    def _extract_coords(self, text):
        """Parse (x, y) from model output"""
        matches = re.findall(r"\((-?\d*\.?\d+),\s*(-?\d*\.?\d+)\)", text)
        if matches:
            return tuple(map(int, matches[0]))
        return 0, 0


# ============================================
# STEP 5: EXECUTOR (PyAutoGUI)
# ============================================
    
    def execute_action(self, action, coords=None):
        """
        Execute the physical action
        """
        if action.startswith("Click"):
            if coords:
                x, y = coords
                print(f"Moving to ({x}, {y})...")
                pyautogui.moveTo(x, y, duration=0.5)
                # pyautogui.click()
                pyautogui.leftClick()
                return f"Clicked at ({x}, {y})"
        
        elif action.startswith("Type"):
            # Extract text to type
            text = re.search(r"'([^']*)'", action)
            if text:
                text = text.group(1)
                pyautogui.typewrite(text, interval=0.1)
                return f"Typed: {text}"
        
        return "Unknown action"


# ============================================
# STEP 6: MAIN LOOP
# ============================================
    
    def run(self, task, max_steps=10):
        """
        Main agent loop
        """
        print(f"Starting task: {task}\n")
        
        # Reset history for new task
        self.history = []
        
        for step in range(max_steps):
            print(f"\n{'='*50}")
            print(f"STEP {step + 1}")
            print(f"{'='*50}")
            
            # Capture screenshot
            screenshot = pyautogui.screenshot()
            screenshot_base64 = self._pil_to_base64(screenshot)
            
            # PLAN: What to do?
            print("🧠 Planning with Claude...")
            action = self.plan_action(task, screenshot_base64, history=self.history)
            print(f"   → Action: {action}")
            
            if action == "DONE":
                print("\n✅ Task complete!")
                break
            
            # GROUND: Where is it?
            if action.startswith("Click"):
                print("🎯 Grounding with Gelato...")
                coords = self.ground_element(screenshot_base64, action)
                print(f"   → Coordinates: {coords}")
            else:
                coords = None
            
            # EXECUTE: Do it
            print("⚡ Executing action...")
            result = self.execute_action(action, coords)
            print(f"   → Result: {result}")
            
            # Record action in history
            self.history.append({
                "step": step + 1,
                "action": action,
                "result": result,
                "coords": coords
            })
    
    def _pil_to_base64(self, pil_image):
        """Convert PIL image to base64 string with compression"""
        # Resize image to reduce size if needed
        max_size = (1920, 1080)  # Max resolution
        pil_image.thumbnail(max_size, Image.Resampling.LANCZOS)
        
        buffered = io.BytesIO()
        # Use JPEG with quality setting to reduce file size
        pil_image.convert('RGB').save(buffered, format="JPEG", quality=85, optimize=True)
        img_bytes = buffered.getvalue()
        
        # Check if still too large and reduce quality further if needed
        while len(img_bytes) > 4 * 1024 * 1024:  # 4MB threshold for safety
            buffered = io.BytesIO()
            quality = max(50, int(85 * (4 * 1024 * 1024 / len(img_bytes))))
            pil_image.convert('RGB').save(buffered, format="JPEG", quality=quality, optimize=True)
            img_bytes = buffered.getvalue()
        
        return base64.b64encode(img_bytes).decode('utf-8')


# ============================================
# STEP 7: USAGE EXAMPLES
# ============================================

if __name__ == "__main__":
    
    # Example 1: Using Anthropic's OpenAI-compatible endpoint
    agent = ComputerUseAgent(
        claude_api_key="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",
        gelato_api_key="dummy",
        gelato_base_url="http://192.168.8.147:9292/v1",  
        # claude_base_url="https://openrouter.ai/api/v1" 
        claude_base_url="http://192.168.8.147:9292/v1" 
    )
    
    # Run the agent
    agent.run("close the terminal window in VS Code")
