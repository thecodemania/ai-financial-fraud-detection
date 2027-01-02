#!/bin/bash
cd ~/Projects/ai-financial-fraud-detection
source .venv/bin/activate
uvicorn src.api.main:app --reload &
sleep 2
open frontend/login.html
wait