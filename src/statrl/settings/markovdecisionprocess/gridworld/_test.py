from statrl.settings.markovdecisionprocess.gridworld.envs.gridworlds import GridWorld
from statrl.settings.markovdecisionprocess.gridworld.agents.Random import Random
from statrl.settings.markovdecisionprocess.gridworld.agents.Oracle import MDPOracle as Oracle
from statrl.settings.markovdecisionprocess.gridworld.interaction import MDPInteraction
from statrl.experiments.massiveruns import runLargeMulticoreExperiment

from pathlib import Path

from statrl.settings.markovdecisionprocess.discrete_nostructure.renderers.occupancyRenderer import OccupancyHTMLRenderer

def test_render() -> None:
    env = GridWorld(sizeX=3,sizeY=3)
    env.displayname="Gridworld - 3x3 states"
    random = Random(env)
    oracle = Oracle(env)
    interaction = MDPInteraction()

    interaction.renderrun(env, oracle, 10)
    interaction.renderrun(env, random, 10)

def test_load() -> None:

    from statrl.experiments.utils import load, make
    settings_dir = Path(__file__).resolve().parent
    envs = load(str(settings_dir / "envs" /"environments.yaml"))
    env = make(envs["grid-random-88"])

    random = Random(env)
    interaction = MDPInteraction()

    interaction.renderrun(env, random, 40)

def test_run() -> None:
    env = GridWorld(sizeX=3,sizeY=3)
    env.displayname="Gridworld - 3x3 states"
    interaction = MDPInteraction()
    random = Random(env)
    #agent.py= IMEDRL(env.nS, env.nA)
    oracle = Oracle(env)

    scores1=interaction.run(env, random, horizon=10)
    print(f"{env.name}:{random.name}: \t{scores1}")
    scores0=interaction.run(env, oracle, horizon=10)
    print(f"{env.name}:{oracle.name}:\t{scores0}")


def test_algos() -> None:

    from statrl.experiments.utils import load, make,makealgo
    settings_dir = Path(__file__).resolve().parent
    envs = load(str(settings_dir / "envs" /"environments.yaml"))
    env = make(envs["grid-random-88"])

    interaction = MDPInteraction()

    algos = load(str(settings_dir / "agents/agents.yaml"))
    for alg in algos:
        algo = makealgo(algos[alg], env)
        interaction.renderrun(env, algo, 10)

def test_massive() -> None:
    from statrl.settings.markovdecisionprocess.discrete_nostructure.agents.IMED_RL import IMEDRL
    from statrl.settings.markovdecisionprocess.discrete_nostructure.agents.PSRL import PSRL

    env = GridWorld(sizeX=3,sizeY=3)
    env.displayname="Gridworld - 3x3 states"
    nA=env.nA
    nS=env.nS

    interaction = MDPInteraction()
    agents = [IMEDRL(nS, nA),PSRL(nS, nA)]
    oracle = Oracle(env)
    runLargeMulticoreExperiment(env,agents,oracle, interaction,timeHorizon=1000,  nbReplicates=50)



def test_gridworld_occupancy_render(output_dir="renderings"):
    env = GridWorld(sizeX=7, sizeY=7, seed=7)
    env.displayname = "GridWorld — Cesaro occupancy"
    oracle = Oracle(env)
    path = OccupancyHTMLRenderer(
        output_dir=output_dir,
        filename="gridworld_occupancy.html",
    ).render(env, oracle)
    print(f"GridWorld occupancy visualization written to: {Path(path).resolve()}")
    return path


def test():
    test_run()
    test_render()
    test_gridworld_occupancy_render()
    test_load()
    test_algos()
    test_massive()

if __name__ == "__main__":
    test()

