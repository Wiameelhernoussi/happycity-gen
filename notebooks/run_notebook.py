"""Exécute le notebook de haut en bas (depuis la racine du dépôt) : python notebooks/run_notebook.py"""
import nbformat, os
from nbclient import NotebookClient
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "01_pilote_marrakech.ipynb")
nb = nbformat.read(p, 4)
try:
    NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": os.path.dirname(p)}}).execute()
finally:
    nbformat.write(nb, p)
print("notebook exécuté sans erreur")
