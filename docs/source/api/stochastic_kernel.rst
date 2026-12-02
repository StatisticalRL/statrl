Kernel bandits
==============

Protocol
--------

.. currentmodule:: statrl.settings.bandits.stochastic.kernel

.. autosummary::
   :toctree: generated/
   :nosignatures:

   agent.KernelBanditAgent
   environment.KernelBanditEnv
   interaction.KernelBanditInteraction

Agents
------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   agents.KernelUCB.KernelUCBKnownVariance
   agents.KernelUCB.KernelUCBUnknownVariance
   agents.KernelTS.KernelTSKnownVariance
   agents.KernelTS.KernelTSUnknownVariance
   agents._Oracle.Oracle
   agents._Random.Random

Kernels and environments
------------------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   envs.kernels.RBFKernel
   envs.kernels.Matern32Kernel
   envs.kernels.Matern52Kernel
   envs.kernels.KernelBandit
