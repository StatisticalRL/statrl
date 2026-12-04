from statrl.settings.bandits.stochastic.batch.envs.parametric import BatchBernoulliBandit
from statrl.settings.bandits.stochastic.batch.agents.Oracle import Oracle
from statrl.settings.bandits.stochastic.batch.agents.Random import Random
from statrl.settings.bandits.stochastic.batch.interaction import BatchBanditInteraction

from statrl.experiments.massiveruns import runLargeMulticoreExperiment

from pathlib import Path


def test_run() -> None:

    means=[0.2,0.9,0.7,0.5]

    env = BatchBernoulliBandit(means,batchschedule="quadratic")
    interaction = BatchBanditInteraction()
    oracle = Oracle(env)

    scores0=interaction.run(env, oracle, horizon=10)
    print(f"{env.name}:\t{oracle.name}:\t{scores0}")


    random = Random(env)
    scores0=interaction.run(env, random, horizon=10)
    print(f"{env.name}:\t{random.name}:\t{scores0}")



def test_algos() -> None:

    from statrl.experiments.utils import load, make,makealgo
    settings_dir = Path(__file__).resolve().parent
    envs = load(str(settings_dir / "envs" /"environments.yaml"))
    env = make(envs["bern-quadratic6"])

    interaction = BatchBanditInteraction()

    algos = load(str(settings_dir / "agents/agents.yaml"))
    for alg in algos:
        algo = makealgo(algos[alg], env)
        interaction.renderrun(env, algo, 10)

def test_massive() -> None:

    #from statrl.settings.bandits.batch.agents.BatchIMED import BatchIMED
    from statrl.settings.bandits.stochastic.batch.agents.BCB import BCB
    from statrl.settings.bandits.stochastic.batch.agents.BABA import BABA
    from statrl.settings.bandits.stochastic.batch.agents.BABA import BABA2
    means=[0.2,0.9,0.7,0.5]

    env = BatchBernoulliBandit(means,batchschedule="quadratic")
    #env = BatchTruncatedGaussianBandit(means,batchschedule="linear")
    #SETUP timehorizon appropriately when changing batchschedule.
    interaction = BatchBanditInteraction()
    horizon=30
    oracle = Oracle(env)
    agents = [BCB(env.number_arms),
              BABA(env.number_arms, horizon=horizon),
              BABA2(env.number_arms, horizon=horizon),
              BABA2(env.number_arms, horizon=horizon, bound=1.0,
                   kl_type='bernoulli' if 'bern' in env.name else 'gaussian'),
              #BatchIMED(env.number_arms,bound=1,batchagnostic=True),
              #BatchIMED(env.number_arms,bound=1,batchagnostic=False)
              ]
    runLargeMulticoreExperiment(env,agents,oracle, interaction,timeHorizon=horizon,  nbReplicates=300)


def test():
    test_run()
    #test_render()
    #test_load()
    test_algos()
    test_massive()

if __name__ == "__main__":
    test()
