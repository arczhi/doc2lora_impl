#!/usr/bin/env python3
"""
Quick chat comparison script.

Loads a document, trains both Standard LoRA and D2L, then starts chat.
This is a simplified wrapper around test_interactive.py.

Usage:
    python chat_compare.py --data document.txt --model-size 0.5B
"""
import sys
from test_interactive import main

if __name__ == "__main__":
    # Forward to test_interactive's main
    sys.argv = [sys.argv[0]] + sys.argv[1:]
    # Map --data to --data-file for convenience
    for i, arg in enumerate(sys.argv):
        if arg == "--data":
            sys.argv[i] = "--data-file"
    main()
