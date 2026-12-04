
from statrl.settings.bandits.stochastic.kernel.agents.Random import Random
from statrl.settings.bandits.stochastic.kernel.agents.Oracle import Oracle
from statrl.settings.bandits.stochastic.kernel.interaction import KernelBanditInteraction
from statrl.experiments.massiveruns import runLargeMulticoreExperiment
from pathlib import Path

def test_load() -> None:

    from statrl.experiments.utils import load, make

    settings_dir = Path(__file__).resolve().parent
    envs = load(str(settings_dir / "envs" /"environments.yaml"))
    #env = make(envs["rbf_1d_100"])
    env = make(envs["rbf_2d_20"])

    random = Random(env)
    _oracle = Oracle(env)
    interaction = KernelBanditInteraction()

    interaction.renderrun(env, random, 10)



def test_massive() -> None:
    from statrl.settings.bandits.stochastic.kernel.agents.KernelUCB import KernelUCBKnownVariance
    from statrl.settings.bandits.stochastic.kernel.agents.KernelTS import KernelTSKnownVariance
    from statrl.settings.bandits.stochastic.kernel.agents.KernelUCB import KernelUCBUnknownVariance
    from statrl.settings.bandits.stochastic.kernel.agents.KernelTS import KernelTSUnknownVariance

    from statrl.experiments.utils import load, make
    settings_dir = Path(__file__).resolve().parent
    envs = load(str(settings_dir / "envs" /"environments.yaml"))
    env = make(envs["rbf_1d_100"])

    interaction = KernelBanditInteraction()

    agents = [Random(env),
              KernelUCBKnownVariance(env,sigma=env.noise_std),
              KernelTSKnownVariance(env,sigma=env.noise_std),
              KernelUCBUnknownVariance(env),
              KernelTSUnknownVariance(env),
              ]
    oracle = Oracle(env)
    runLargeMulticoreExperiment(env,agents,oracle, interaction,timeHorizon=100,  nbReplicates=10)


def test():
    #test_run()
    #test_render()
    test_load()
    #test_algos()
    test_massive()

if __name__ == "__main__":
    test()
