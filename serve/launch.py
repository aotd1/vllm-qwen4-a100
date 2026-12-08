#!/usr/bin/env python3
"""Launch the recorded argument list without a shell or mutable model alias."""
import json
import os
import sys
from pathlib import Path

args=json.loads(Path('/opt/qwen4-a100-recipe/server-args.json').read_text())
assert isinstance(args,list) and all(isinstance(x,str) for x in args)
os.execvp('vllm',['vllm',*args,*sys.argv[1:]])
