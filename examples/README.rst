Examples
========

Runnable scripts under ``examples/`` in the repository. The documentation build
runs each one. Each script also runs on its own and writes a logfile and regret figures to a temporary directory:

.. code-block:: bash

   python examples/plot_bandit_regret.py

Short, self-contained snippets live in the docstrings themselves, under
``Examples``. They run in CI, so they cannot drift from the code. The
:doc:`../quickstart` is the shortest path from install to a regret number.
