"""Запуск интерфейса из PyCharm: правый клик по файлу -> Run 'run'."""
import os
import sys

from streamlit.web import cli as stcli

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here)
    sys.argv = ["streamlit", "run", os.path.join(here, "app.py")]
    sys.exit(stcli.main())
