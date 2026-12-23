"""Run the RAG command-line interface with python -m src."""

from .cli import main

import logging
from rich.logging import RichHandler

logging.basicConfig(format="'%(name)s' %(message)s", handlers=[RichHandler()])
logger = logging.getLogger("rich")



if __name__ == "__main__":
    main()
