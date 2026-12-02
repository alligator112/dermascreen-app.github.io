"""Проверка синтаксиса ноутбуков без исполнения команд и обучения."""

import json
from pathlib import Path
import re
import unittest


class NotebookSyntaxTest(unittest.TestCase):
    def test_python_cells_compile(self):
        experiments = Path(__file__).resolve().parents[1] / 'experiments'
        for notebook in sorted(experiments.rglob('*.ipynb')):
            cells = json.loads(notebook.read_text(encoding='utf-8'))['cells']
            for index, cell in enumerate(cells, 1):
                if cell['cell_type'] != 'code':
                    continue
                source = ''.join(cell['source'])
                # Команды оболочки и однострочные команды IPython обрабатывает Colab.
                source = re.sub(r'^([ 	]*)[!%].*$', r'\1pass', source, flags=re.MULTILINE)
                with self.subTest(notebook=notebook.name, cell=index):
                    compile(source, f'{notebook.name}, ячейка {index}', 'exec')
