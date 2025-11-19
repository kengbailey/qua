from openai import OpenAI
import pyautogui
from PIL import Image
import io
import re
import base64
import os
import json
from dotenv import load_dotenv

load_dotenv()


# ============================================
# STEP 2: INITIALIZE CLIENTS
# ============================================

class ComputerUseAgent:
    def __init__(
        self,
        planner_api_key=None,
        grounder_api_key=None,
        planner_base_url=None,
        grounder_base_url=None,
        planner_model=None,
        grounder_model=None,
    ):
        # Planner client (via OpenAI-compatible API)
        self.planner_client = OpenAI(
            api_key=planner_api_key or os.getenv("PLANNER_API_KEY"),
            base_url=planner_base_url or os.getenv("PLANNER_BASE_URL")
        )
        
        # Grounder client (via your inference endpoint)
        self.grounder_client = OpenAI(
            api_key=grounder_api_key or os.getenv("GROUNDER_API_KEY"),
            base_url=grounder_base_url or os.getenv("GROUNDER_BASE_URL")
        )
        
        # Model names
        self.planner_model = planner_model or os.getenv("PLANNER_MODEL")
        self.grounder_model = grounder_model or os.getenv("GROUNDER_MODEL")
        
        # Get screen dimensions
        self.screen_width, self.screen_height = pyautogui.size()

        # Initialize action history
        self.history = []


# ============================================
# STEP 3: PLANNER (Claude via OpenAI API)
# ============================================
    
    def generate_master_plan(self, task, screenshot_base64):
        """
        Breaks the high-level task into a checklist of steps, considering current state.
        """
        print("🧠 Generating Master Plan...")
        try:
            response = self.planner_client.chat.completions.create(
                model=self.planner_model,
                max_tokens=1024,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a precise task planner. Analyze the provided screenshot to understand the current state (active window, open apps). Break the user's request into a concise, sequential checklist of high-level steps, avoiding redundant actions if the state is already suitable (e.g., don't open browser if already open)."
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{screenshot_base64}"}
                            },
                            {
                                "type": "text",
                                "text": f"Task: {task}\n\nReturn a JSON object with two keys:\n1. 'assessment': A brief description of the current state.\n2. 'steps': A list of strings for the plan.\n\nExample:\n{{\n  \"assessment\": \"Chrome is open showing Google.\",\n  \"steps\": [\"Click search bar\", \"Type query\"]\n}}"
                            }
                        ]
                    }
                ]
            )
            content = response.choices[0].message.content.strip()
            # Clean up markdown code blocks if present
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()
            
            result = json.loads(content)
            if isinstance(result, dict) and "steps" in result:
                print(f"🧐 Assessment: {result.get('assessment', 'No assessment provided')}")
                return result["steps"]
            elif isinstance(result, list): # Fallback if model returns just list
                return result
            else:
                print("⚠️ Invalid plan format. Defaulting to single step.")
                return [task]
                
        except Exception as e:
            print(f"Error generating master plan: {e}")
            return [task] # Fallback to single step

    def plan_action(self, task, step_name, screenshot_base64, history=None, prev_screenshot_base64=None):
        """
        Claude decides WHAT to do next for the current step
        Returns: List of action instructions
        """
        # Build history context if available
        history_text = ""
        if history:
            # Limit to last 5 steps to prevent prompt bloat
            recent_history = history[-5:]
            history_text = "\n\nPrevious actions taken:\n"
            for entry in recent_history:
                history_text += f"{entry['step']}. {entry['action']} → {entry['result']}\n"
        
        # Construct messages
        content_list = []
        
        # Add previous screenshot if available
        if prev_screenshot_base64:
            content_list.append({
                "type": "text",
                "text": "Image 1: Previous State (Before last action)"
            })
            content_list.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{prev_screenshot_base64}"
                }
            })
            content_list.append({
                "type": "text",
                "text": "Image 2: Current State (After last action)"
            })
        
        # Add current screenshot
        content_list.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{screenshot_base64}"
            }
        })
        
        # Add text prompt
        prompt_text = f"""Overall Goal: {task}
Current Step: {step_name}
{history_text}
Compare the previous state (if provided) and current state. Did the last action succeed? Is the current step DONE?
What is the next sequence of actions to take? Respond with a JSON list of specific instructions.
FOCUS ONLY on the 'Current Step'. Do NOT perform actions for future steps. If the 'Current Step' is done, output ["DONE"].
Format: ["Click [element]", "Type '[text]'", "Press [key]", ...] or ["DONE"] if the step is complete.

Examples:
- ["Click the address bar", "Type 'google.com'", "Press Enter"]
- ["Scroll Down 500", "Click the first result"]
- ["DONE"]
"""
        content_list.append({
            "type": "text",
            "text": prompt_text
        })

        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self.planner_client.chat.completions.create(
                    model=self.planner_model,
                    max_tokens=1024,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a precise computer control agent. Output a JSON list of actions."
                        },
                        {
                            "role": "user",
                            "content": content_list
                        }
                    ]
                )
                
                content = response.choices[0].message.content.strip()
                
                # Clean up markdown code blocks if present
                if "```json" in content:
                    content = content.split("```json")[1].split("```")[0].strip()
                elif "```" in content:
                    content = content.split("```")[1].split("```")[0].strip()

                # Validate content
                if not content:
                    print(f"⚠️ Planner returned empty response. Retrying ({attempt + 1}/{max_retries})...")
                    continue
                
                try:
                    actions = json.loads(content)
                    if isinstance(actions, list):
                        return actions
                    else:
                        print(f"⚠️ Planner returned invalid JSON (not a list). Retrying...")
                except json.JSONDecodeError:
                     print(f"⚠️ Planner returned invalid JSON. Retrying...")
                     continue
                     
            except Exception as e:
                print(f"Error in plan_action (attempt {attempt + 1}/{max_retries}): {e}")
        
        return ["WAIT"]

    def verify_step_completion(self, step_name, screenshot_base64):
        """
        Asks the Planner if the current step is complete based on the screenshot.
        """
        print(f"🔍 Verifying step completion: '{step_name}'...")
        try:
            response = self.planner_client.chat.completions.create(
                model=self.planner_model,
                max_tokens=10,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{screenshot_base64}"}
                            },
                            {
                                "type": "text",
                                "text": f"Look at the image. Has the step '{step_name}' been successfully completed? Answer exactly YES or NO."
                            }
                        ]
                    }
                ]
            )
            content = response.choices[0].message.content.strip().upper()
            print(f"   → Verification result: {content}")
            return "YES" in content
        except Exception as e:
            print(f"Error verifying step: {e}")
            return False


# ============================================
# STEP 4: GROUNDER (Gelato via OpenAI API)
# ============================================
    def ground_element(self, screenshot_base64, instruction):
        """
        Gelato finds WHERE the element is
        Returns: (x, y) in screen coordinates
        """
        # Prepare the grounding prompt
        prompt = self._get_grounder_prompt(instruction)
        
        try:
            response = self.grounder_client.chat.completions.create(
                model=self.grounder_model,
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
            
        except Exception as e:
            print(f"Error in ground_element: {e}")
            return 0, 0
    
    def _extract_coords(self, text):
        """Parse (x, y) from model output"""
        matches = re.findall(r"\((-?\d*\.?\d+),\s*(-?\d*\.?\d+)\)", text)
        if matches:
            return tuple(map(int, matches[0]))
        return 0, 0
    def _get_grounder_prompt(self, instruction):
        return f"""You are an expert UI element locator.
Given a GUI image and a user's element description, provide the coordinates of the specified element as a single (x,y) point.
The image resolution is height {self.screen_height} and width {self.screen_width}.
For elements with area, return the center point.
Output the coordinate pair exactly: (x,y)

Element to locate: {instruction}"""

# ============================================
# STEP 5: EXECUTOR (PyAutoGUI)
# ============================================
    
    def execute_action(self, action, coords=None):
        """
        Execute the physical action
        """
        try:
            if action.startswith("Click"):
                if coords:
                    x, y = coords
                    if x == 0 and y == 0:
                        return "Failed to ground element (0,0)"
                        
                    print(f"Moving to ({x}, {y})...")
                    pyautogui.moveTo(x, y, duration=0.5)
                    # pyautogui.click()
                    pyautogui.leftClick()
                    return f"Clicked at ({x}, {y})"
            
            elif action.startswith("Right Click"):
                if coords:
                    x, y = coords
                    if x == 0 and y == 0:
                        return "Failed to ground element (0,0)"
                    print(f"Right Clicking at ({x}, {y})...")
                    pyautogui.moveTo(x, y, duration=0.5)
                    pyautogui.rightClick()
                    return f"Right Clicked at ({x}, {y})"

            elif action.startswith("Double Click"):
                if coords:
                    x, y = coords
                    if x == 0 and y == 0:
                        return "Failed to ground element (0,0)"
                    print(f"Double Clicking at ({x}, {y})...")
                    pyautogui.moveTo(x, y, duration=0.5)
                    pyautogui.doubleClick()
                    return f"Double Clicked at ({x}, {y})"

            elif action.startswith("Type"):
                # Extract text to type
                text = re.search(r"'([^']*)'", action)
                if text:
                    text = text.group(1)
                    pyautogui.typewrite(text, interval=0.1)
                    return f"Typed: {text}"
            
            elif action.startswith("Press"):
                # Extract key to press
                key = action.replace("Press", "").strip().lower()
                pyautogui.press(key)
                return f"Pressed: {key}"

            elif action.startswith("Scroll"):
                # Format: Scroll [Up/Down] [amount]
                parts = action.split()
                if len(parts) >= 3:
                    direction = parts[1].lower()
                    try:
                        amount = int(parts[2])
                        if direction == "down":
                            amount = -amount
                        pyautogui.scroll(amount)
                        return f"Scrolled {direction} {abs(amount)}"
                    except ValueError:
                        return "Invalid scroll amount"

            elif action.startswith("Hotkey"):
                # Format: Hotkey [key1] [key2] ...
                keys = action.replace("Hotkey", "").strip().split()
                if keys:
                    pyautogui.hotkey(*keys)
                    return f"Executed hotkey: {'+'.join(keys)}"
            
            elif action == "WAIT":
                return "Waiting due to error"
            
            return "Unknown action"
            
        except Exception as e:
            return f"Execution error: {e}"


# ============================================
# STEP 6: MAIN LOOP
# ============================================
    
    def run(self, task, max_steps_per_item=10):
        """
        Main agent loop with Master Plan
        """
        print(f"Starting task: {task}\n")
        
        # Capture initial screenshot for planning
        print("📸 Capturing initial state...")
        initial_screenshot = pyautogui.screenshot()
        initial_screenshot_base64 = self._pil_to_base64(initial_screenshot)

        # Generate Master Plan
        master_plan = self.generate_master_plan(task, initial_screenshot_base64)
        print(f"📋 Master Plan: {master_plan}")
        
        for i, step_name in enumerate(master_plan):
            print(f"\n{'='*50}")
            print(f"📍 Executing Step {i+1}/{len(master_plan)}: {step_name}")
            print(f"{'='*50}")
            
            # Reset history for new step
            self.history = []
            last_screenshot_base64 = None
            
            for step in range(max_steps_per_item):
                print(f"\n--- Sub-step {step + 1} ---")
                
                # Capture screenshot
                screenshot = pyautogui.screenshot()
                screenshot_base64 = self._pil_to_base64(screenshot)
                
                # Verify if step is already done
                if self.verify_step_completion(step_name, screenshot_base64):
                    print(f"\n✅ Step '{step_name}' verified complete!")
                    break

                # PLAN: What to do?
                print("🧠 Planning with Planner...")
                actions = self.plan_action(task, step_name, screenshot_base64, history=self.history, prev_screenshot_base64=last_screenshot_base64)
                print(f"   → Actions: {actions}")
                
                # Update last screenshot
                last_screenshot_base64 = screenshot_base64
                
                if "DONE" in actions:
                    print(f"\n✅ Step '{step_name}' complete!")
                    break
                
                if "WAIT" in actions:
                    print("⚠️ Planner requested WAIT. Retrying...")
                    continue
                
                # Execute Action Chain
                for action in actions:
                    # GROUND: Where is it?
                    if action.startswith("Click") or action.startswith("Right Click") or action.startswith("Double Click"):
                        print(f"🎯 Grounding: {action}...")
                        coords = self.ground_element(screenshot_base64, action)
                        print(f"   → Coordinates: {coords}")
                    else:
                        coords = None
                    
                    # EXECUTE: Do it
                    print(f"⚡ Executing: {action}...")
                    result = self.execute_action(action, coords)
                    print(f"   → Result: {result}")
                    
                    # Record action in history
                    self.history.append({
                        "step": step + 1,
                        "action": action,
                        "result": result,
                        "coords": coords
                    })
        
        print("\n🎉 All steps in Master Plan complete!")
    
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
    
    agent = ComputerUseAgent()
    
    # Run the agent
    agent.run("find me the wikipedia page about Rob Dyrdek")
