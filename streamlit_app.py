"""Streamlit Cloud entrypoint shim.

The public app is still configured to start from this file. The UI lives in
`app.py` and the `ui/` package.
"""

from app import main

main()
