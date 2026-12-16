@echo off
rem Double-click this file to watch the robot stack the red cube on the green cube.
echo Starting the robot. Please wait...
wsl -d Ubuntu-22.04 --cd "%~dp0." -- bash -c "~/vla-venv/bin/python run.py --no-llm --wrist --seed 2 --prompt 'Stack the red cube on the green cube'"
pause
