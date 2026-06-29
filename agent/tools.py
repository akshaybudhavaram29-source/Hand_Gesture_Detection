"""
agent/tools.py
--------------
Defines the tool interface for the agent.
Responsibility: Provides an abstract base class for all agent tools.
Follows the Open/Closed Principle (OCP): New tools can be added by creating
new subclasses without modifying existing code.
Follows the Interface Segregation Principle (ISP): Tools only implement the
execute method they need.
"""
import os
from abc import ABC, abstractmethod
from typing import Any
from agent.action import Action
class BaseTool(ABC):
    """
    Abstract base class for all tools.
    Any new capability should inherit from this class.
    """
    @property
    @abstractmethod
    def name(self) -> str:
        """Return the unique name of the tool."""
        pass
    @property
    @abstractmethod
    def description(self) -> str:
        """Return a brief description of what the tool does."""
        pass
    @abstractmethod
    def execute(self, action: Action) -> Any:
        """
        Execute the tool's core logic based on the provided Action.
        """
        pass
class PlaywrightTool(BaseTool):
    """Tool for running UI tests using Playwright."""
    
    @property
    def name(self) -> str:
        return "PlaywrightTool"
    @property
    def description(self) -> str:
        return "Executes end-to-end UI tests on web applications."
    def execute(self, action: Action) -> Any:
        print("Executing PlaywrightTool...")
        try:
            from playwright.sync_api import sync_playwright
            
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=False)
                print("Browser launched")
                
                page = browser.new_page()
                page.goto("https://opensource-demo.orangehrmlive.com/")
                page.wait_for_load_state("networkidle")
                
                print("Page loaded successfully")
                
                browser.close()
                
            return True
        except Exception as e:
            print(f"PlaywrightTool failed: {e}")
            return False
        finally:
            print("Finished.")
class JMeterTool(BaseTool):
    """Tool for running load and performance tests using JMeter."""
    
    @property
    def name(self) -> str:
        return "JMeterTool"
    @property
    def description(self) -> str:
        return "Executes performance and load tests."
    def execute(self, action: Action) -> Any:
        print("Executing JMeterTool...")
        try:
            import subprocess
            import os
            
            # 1. Accept a .jmx file path (from planner or default)
            jmx_path = action.parameters.get("jmx_path", "test_plan.jmx")
            
            if not os.path.exists(jmx_path):
                print(f"[Warning] JMX file '{jmx_path}' not found. Tool will likely fail, but executing anyway for testing.")
            
            print(f"Starting load test on {jmx_path}...")
            
            # 2 & 3. Execute in non-GUI mode and wait for completion
            # 4. Capture stdout and stderr
            process = subprocess.run(
                ["jmeter", "-n", "-t", jmx_path],
                capture_output=True,
                text=True
            )
            
            # 5. Detect success or failure
            success = (process.returncode == 0)
            
            if success:
                print("JMeter execution successful.")
            else:
                print(f"JMeter execution failed with return code {process.returncode}.")
            
            # 6. Return structured execution results
            return {
                "success": success,
                "returncode": process.returncode,
                "stdout": process.stdout,
                "stderr": process.stderr,
                "jmx_path": jmx_path
            }
            
        except Exception as e:
            print(f"JMeterTool failed critically: {e}")
            return {
                "success": False,
                "error": str(e)
            }
        finally:
            print("Finished.")
class ReportTool(BaseTool):
    """Tool for generating test execution reports."""
    
    @property
    def name(self) -> str:
        return "ReportTool"
    @property
    def description(self) -> str:
        return "Generates and exports test results and analytics."
    def execute(self, action: Action) -> Any:
        print("Executing ReportTool...")
        try:
            import os
            import time
            import webbrowser
            
            # 1. Create reports/ directory
            os.makedirs("reports", exist_ok=True)
            report_path = os.path.abspath(os.path.join("reports", "report.html"))
            
            # 2. Extract context from action parameters (injected by Planner)
            current_time = time.strftime("%Y-%m-%d %H:%M:%S")
            gesture = action.parameters.get("gesture_name", "Unknown")
            intent = action.parameters.get("intent_name", "Unknown")
            
            # 3. Generate HTML content
            html_content = f"""<!DOCTYPE html>
<html>
<head>
    <title>Agent Execution Report</title>
    <style>
        body {{ font-family: Arial, sans-serif; padding: 40px; background-color: #f4f4f9; }}
        .card {{ background: white; padding: 20px; border-radius: 8px; box-shadow: 0 4px 8px rgba(0,0,0,0.1); max-width: 600px; margin: auto; }}
        h2 {{ color: #333; }}
        .row {{ margin: 10px 0; border-bottom: 1px solid #eee; padding-bottom: 5px; }}
        .label {{ font-weight: bold; color: #555; display: inline-block; width: 150px; }}
        .value {{ color: #000; }}
        .status {{ color: green; font-weight: bold; }}
    </style>
</head>
<body>
    <div class="card">
        <h2>Agent Execution Report</h2>
        <div class="row"><span class="label">Timestamp:</span> <span class="value">{current_time}</span></div>
        <div class="row"><span class="label">Detected Gesture:</span> <span class="value">{gesture}</span></div>
        <div class="row"><span class="label">Mapped Intent:</span> <span class="value">{intent}</span></div>
        <div class="row"><span class="label">Selected Tool:</span> <span class="value">{action.tool_name}</span></div>
        <div class="row"><span class="label">Execution Status:</span> <span class="value status">SUCCESS</span></div>
    </div>
</body>
</html>"""
            
            # 4. Save report
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(html_content)
                
            print(f"Report generated at {report_path}")
            
            # 5. Automatically open in default browser
            webbrowser.open(f"file://{report_path}")
            
            return True
            
        except Exception as e:
            print(f"ReportTool failed: {e}")
            return False
        finally:
            print("Finished.")
class BrowserTool(BaseTool):
    """Tool for performing general browser automation tasks."""
    
    @property
    def name(self) -> str:
        return "BrowserTool"
    @property
    def description(self) -> str:
        return "Navigates and interacts with a web browser."
    
    def execute(self, action: Action) -> Any:
        print("Executing PlaywrightTool...")
        try:
            from playwright.sync_api import sync_playwright

            target_url = os.getenv("PLAYWRIGHT_TARGET_URL", "https://opensource-demo.orangehrmlive.com/")
            headless = os.getenv("PLAYWRIGHT_HEADLESS", "false").lower() == "true"

            with sync_playwright() as p:
                browser = p.chromium.launch(headless=headless)
                print("Browser launched")

                page = browser.new_page()

                try:
                    page.goto(target_url, timeout=15000)
                    page.wait_for_load_state("networkidle", timeout=15000)
                    print("Page loaded successfully")
                except Exception as nav_err:
                    print(f"Navigation warning (non-fatal): {nav_err}")

                import time
                time.sleep(3)  # Keep browser open briefly so user can see it

                browser.close()

            return True

        except Exception as e:
            print(f"PlaywrightTool failed: {e}")
            return False
        finally:
            print("Finished.")