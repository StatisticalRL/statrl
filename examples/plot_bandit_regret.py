"""
Comparing bandit algorithms on a Bernoulli instance
===================================================

Benchmarks IMED against uniform exploration on a three-armed Bernoulli bandit
and plots the regret of each, averaged over replicates.

This is the shape of every experiment in ``statrl``: build an environment, list
the agents to compare, add an oracle to define zero regret, and hand the four to
:func:`~statrl.experiments.massiveruns.runLargeMulticoreExperiment`.

Run with::

    python examples/plot_bandit_regret.py

Writes a logfile and regret figures to a temporary directory.
"""

import os
import tempfile

from statrl.experiments.massiveruns import runLargeMulticoreExperiment
from statrl.settings.bandits.stochastic.anytime.agents._Oracle import Oracle
from statrl.settings.bandits.stochastic.anytime.agents._Random import Random
from statrl.settings.bandits.stochastic.anytime.agents.IMED import IMED
from statrl.settings.bandits.stochastic.anytime.envs.parametric import BernoulliBandit
from statrl.settings.bandits.stochastic.anytime.interaction import BanditInteraction
from statrl.settings.utils import klBern, klGauss

# %%
# The environment
# ---------------
#
# Arm 1 is best. The gap to arm 2 is 0.4, wide enough that a good algorithm
# finds the best arm quickly and the regret curve flattens within the horizon.

env = BernoulliBandit([0.2, 0.9, 0.5])
nA = env.number_arms

# %%
# The agents
# ----------
#
# Two divergences on the same rewards: ``klBern`` is the matched choice for
# Bernoulli arms, ``klGauss`` a valid but looser one. Each agent needs a
# distinct name, or two agents share dump filenames and a legend entry.
# :class:`~statrl.settings.bandits.stochastic.anytime.agents._Random.Random`
# gives the baseline of linear regret.

agents = [
    IMED(nA, kullback=klBern, name="IMED-Bernoulli"),
    IMED(nA, kullback=klGauss, name="IMED-Gaussian"),
    Random(env),
]

# %%
# Run the experiment
# ------------------
#
# The oracle always plays the best arm, so its score defines zero regret. The
# harness runs every agent ``nbReplicates`` times in parallel, then plots the
# mean regret with quantile bands. The figure below uses a log scale on the
# regret axis; the linear version is in the output folder.

output_dir = tempfile.mkdtemp(prefix="statrl_") + os.sep

runLargeMulticoreExperiment(
    env,
    agents=agents,
    oracle=Oracle(env),
    interact=BanditInteraction(),
    timeHorizon=1000,
    nbReplicates=20,
    root_folder=output_dir,
)
