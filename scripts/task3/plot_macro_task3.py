
from pathlib import Path
import runpy

if __name__ == '__main__':
    runpy.run_path(str(Path(__file__).with_name('plot_history_task3.py')), run_name='__main__')
