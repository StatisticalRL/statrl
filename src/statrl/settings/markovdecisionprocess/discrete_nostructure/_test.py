from statrl.settings.markovdecisionprocess.discrete_nostructure.envs.riverswim import RiverSwim
from statrl.settings.markovdecisionprocess.discrete_nostructure.agents.Random import Random
from statrl.settings.markovdecisionprocess.discrete_nostructure.agents.Oracle import Opti_swimmer as Oracle
from statrl.settings.markovdecisionprocess.discrete_nostructure.interaction import MDPInteraction
from statrl.experiments.massiveruns import runLargeMulticoreExperiment

from pathlib import Path
from statrl.settings.markovdecisionprocess.discrete_nostructure.occupancy import (
    policy_transition_matrix, cesaro_averages, occupancy_distributions,
)
from statrl.settings.markovdecisionprocess.discrete_nostructure.renderers.occupancyRenderer import OccupancyHTMLRenderer

def test_render() -> None:

    nS=6
    env = RiverSwim(nS)
    env.displayname="Riverswim - 6 states"
    random = Random(env)
    oracle = Oracle(env)
    interaction = MDPInteraction()

    interaction.renderrun(env, oracle, 10)
    interaction.renderrun(env, random, 10)

def test_load() -> None:

    from statrl.experiments.utils import load, make
    settings_dir = Path(__file__).resolve().parent
    envs = load(str(settings_dir / "envs" /"environments.yaml"))
    env = make(envs["randomS10A3"])
    env.displayname="RandomMDP S10 A3"

    #env = make(envs["randomS50A3"])
    #env.displayname="RandomMDP S50 A3"

    random = Random(env)
    interaction = MDPInteraction()

    interaction.renderrun(env, random, 10)

def test_run() -> None:
    nS=6

    env = RiverSwim(nS)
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
    env = make(envs["riverswim_6"])

    interaction = MDPInteraction()

    algos = load(str(settings_dir / "agents/agents.yaml"))
    for alg in algos:
        algo = makealgo(algos[alg], env)
        interaction.renderrun(env, algo, 10)

def test_massive() -> None:
    from statrl.settings.markovdecisionprocess.discrete_nostructure.agents.IMED_RL import IMEDRL
    from statrl.settings.markovdecisionprocess.discrete_nostructure.agents.PSRL import PSRL
    from statrl.settings.markovdecisionprocess.discrete_nostructure.agents.UCRL3 import UCRL3Lazy

    nS=6
    env =RiverSwim(nS)
    nA=env.nA

    interaction = MDPInteraction()
    agents = [UCRL3Lazy(nS, nA),IMEDRL(nS, nA),PSRL(nS, nA)]
    oracle = Oracle(env)
    runLargeMulticoreExperiment(env,agents,oracle, interaction,timeHorizon=1000,  nbReplicates=50)


def test_occupancy_render(output_dir="renderings"):
    from statrl.settings.markovdecisionprocess.discrete_nostructure.agents.Oracle import Opti_controller
    env = RiverSwim(6)
    env.displayname = "RiverSwim — Cesaro occupancy"
    oracle = Opti_controller(env)

    P_pi = policy_transition_matrix(env, oracle)
    matrices = cesaro_averages(P_pi, [2**k for k in range(11)])
    distributions = occupancy_distributions(env.isd, matrices)

    assert P_pi.shape == (env.nS, env.nS)
    assert all(abs(C.sum(axis=1) - 1).max() < 1e-8 for C in matrices.values())
    assert all(abs(d.sum() - 1) < 1e-8 for d in distributions.values())

    path = OccupancyHTMLRenderer(
        output_dir=output_dir,
        filename="riverswim_occupancy.html",
    ).render(env, oracle)
    print(f"Occupancy visualization written to: {Path(path).resolve()}")
    return path


def test():
    test_run()
    test_render()
    test_occupancy_render()
    test_load()
    test_algos()
    test_massive()

if __name__ == "__main__":
    test()
