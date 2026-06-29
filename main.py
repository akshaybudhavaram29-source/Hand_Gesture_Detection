"""
main.py
-------
Entry point for GesturePilotAI.
"""
import os
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

from camera.webcam import Webcam

if __name__ == "__main__":
    camera_index = int(os.getenv("CAMERA_INDEX", 0))
    max_hands    = int(os.getenv("MAX_HANDS", 2))

    print("=" * 45)
    print("   GesturePilotAI  -  Starting Up")
    print("=" * 45)

    webcam = Webcam(camera_index=camera_index, max_hands=max_hands)
    webcam.run()