from statrl.settings.bandits.stochastic.anytime.envs.parametric import BernoulliBandit
from statrl.settings.bandits.stochastic.anytime.agents.Random import Random
from statrl.settings.bandits.stochastic.anytime.agents.Oracle import Oracle
from statrl.settings.bandits.stochastic.anytime.interaction import BanditInteraction
from statrl.experiments.massiveruns import runLargeMulticoreExperiment
from pathlib import Path

def test_render() -> None:

    means=[0.2,0.9,0.7,0.5]

    env = BernoulliBandit(means)
    env.displayname="Bernoulli bandits"
    random = Random(env)
    oracle = Oracle(env)
    interaction = BanditInteraction()

    interaction.renderrun(env, oracle, 10)
    interaction.renderrun(env, random, 10)

def test_load() -> None:

    from statrl.experiments.utils import load, make
    settings_dir = Path(__file__).resolve().parent
    envs = load(str(settings_dir / "envs" /"environments.yaml"))
    env = make(envs["bernoulli_hard"])

    random = Random(env)
    interaction = BanditInteraction()

    interaction.renderrun(env, random, 10)

def test_algos() -> None:

    from statrl.experiments.utils import load, make,makealgo
    settings_dir = Path(__file__).resolve().parent
    envs = load(str(settings_dir / "envs" /"environments.yaml"))
    env = make(envs["bernoulli_hard"])

    interaction = BanditInteraction()

    algos = load(str(settings_dir / "agents/agents.yaml"))
    for alg in algos:
        algo = makealgo(algos[alg], env)
        interaction.renderrun(env, algo, 10)

def test_run() -> None:

    means=[0.2,0.9,0.7,0.5]

    env = BernoulliBandit(means)
    interaction = BanditInteraction()
    random = Random(env)
    oracle = Oracle(env)

    scores1=interaction.run(env, random, horizon=10)
    print(f"{env.name}:{random.name}: \t{scores1}")
    scores0=interaction.run(env, oracle, horizon=10)
    print(f"{env.name}:{oracle.name}:\t{scores0}")


def test_massive() -> None:
    from statrl.settings.bandits.stochastic.anytime.agents.IMED import IMED
    from statrl.settings.bandits.stochastic.anytime.agents.UCB import UCB
    from statrl.settings.bandits.stochastic.anytime.agents.TS import TS

    from statrl.settings.utils import klBern



    from statrl.experiments.utils import load, make
    settings_dir = Path(__file__).resolve().parent
    envs = load(str(settings_dir / "envs" /"environments.yaml"))
    env = make(envs["bernoulli_simple"])

    interaction = BanditInteraction()

    agents = [IMED(env.number_arms,klBern, name="IMED-Bern"),
              #IMED(env.number_arms,klGauss,name="IMED-Gauss"),
              UCB(env.number_arms),
              TS(env.number_arms,name="TS-Bern")]
    oracle = Oracle(env)
    runLargeMulticoreExperiment(env,agents,oracle, interaction,timeHorizon=1000,  nbReplicates=50)

def test():
    test_run()
    test_render()
    test_load()
    test_algos()
    test_massive()

if __name__ == "__main__":
    test()
