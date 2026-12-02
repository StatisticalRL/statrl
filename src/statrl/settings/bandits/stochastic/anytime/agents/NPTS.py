import numpy as np


from statrl.settings.bandits.stochastic.anytime.agent import BanditAgent
from statrl.settings.utils import randmax

class NPTS(BanditAgent):
    """
    Non-Parametric Thompson Sampling (NPTS)
    a.k.a. Bounded Dirichlet Sampling (BDS)

    NPTS [1]_ is the known-bound case of the Bounded Dirichlet Sampling
    family of [2]_. It is a non-parametric Bayesian-inspired bandit algorithm that replaces
    classical parametric posterior sampling (e.g., Beta-Bernoulli) with a
    resampling scheme over empirical reward histories.

    Instead of assuming a parametric reward distribution, it constructs
    random convex combinations of past observations using Dirichlet weights.

    This produces a stochastic estimate of the arm mean without requiring
    explicit distributional assumptions.

    Attributes
    ----------
    bound : float
        Initial artificial reward used to stabilize early sampling.
    nbDraws : np.ndarray
        Number of pulls per arm.
    cumRewards : np.ndarray
        Cumulative reward per arm.
    meanRewards : np.ndarray
        Empirical mean reward per arm.
    rewardHistory : list[list]
        Full reward history per arm (including initialization with `bound`).
    playbuffer : list
        Temporary scheduling buffer used to enforce structured exploration.

    References
    ----------
    .. [1] Riou, C. and Honda, J. "Bandit algorithms based on Thompson
           sampling for bounded reward distributions." *Proceedings of the
           31st International Conference on Algorithmic Learning Theory
           (ALT)*, PMLR 117:777-826, 2020.
    .. [2] Baudry, D., Saux, P. and Maillard, O.-A. "From optimality to
           robustness: Dirichlet sampling strategies in stochastic bandits."
           *Advances in Neural Information Processing Systems (NeurIPS)*, 34,
           2021.

    Examples
    --------
    >>> from statrl.settings.bandits.stochastic.anytime.envs.parametric import BernoulliBandit
    >>> from statrl.settings.bandits.stochastic.anytime.interaction import BanditInteraction
    >>> env = BernoulliBandit([0.2, 0.9, 0.5])
    >>> agent = NPTS(env.number_arms)
    >>> scores = BanditInteraction().run(env, agent, horizon=500)
    >>> int(agent.nbDraws.argmax())          # the agent pulls the best arm most often
    1
    """

    def __init__(self, nbArms, bound=1.0,name="NPTS"):
        """
        Parameters
        ----------
        nbArms : int
            Number of arms in the bandit problem.
        bound : float, optional
            Initial reward seed for each arm (default is 1.0).
        """
        self.nA=nbArms
        self.bound = bound
        if name is None:
            BanditAgent.__init__(self, name="NPTS")
        else:
            BanditAgent.__init__(self, name=name)

    def reset(self):
        """
        Reset the internal state before a new experiment.
        """
        self.nbDraws = np.zeros(self.nA)
        self.cumRewards = np.zeros(self.nA)
        self.meanRewards = np.zeros(self.nA, dtype=float)

        # Each arm starts with a bounded pseudo-observation
        self.rewardHistory = [[self.bound] for _ in range(self.nA)]

        # Buffer controlling exploration order
        self.playbuffer = list(range(self.nA))

    def select_arm(self):
        """
        Select the next arm to pull.

        Returns
        -------
        int
            Index of selected arm.

        Mechanism
        ---------
        - If the internal buffer is non-empty, pop the next arm.
        - Otherwise, recompute a candidate set of under-explored arms:
            * Identify leader arm (most sampled)
            * For each other arm, compute Dirichlet resampled mean
            * Add arms that may compete with leader into buffer
            * If no arm competes, add the leader
        """
        if len(self.playbuffer) == 0:
            leader = randmax(self.nbDraws)
            muleader = self.meanRewards[leader]

            for a in range(self.nA):
                if a != leader:
                    tmua = self._dirichletmean(self.rewardHistory[a])

                    if max(self.meanRewards[a], tmua) >= muleader:
                        self.playbuffer.append(a)

            # No challenger beats the leader: play the leader
            if len(self.playbuffer) == 0:
                self.playbuffer.append(leader)

        return self.playbuffer.pop()

    def _dirichletmean(self, rewards):
        """
        Compute a stochastic non-parametric estimate of the mean reward.

        This is done by sampling Dirichlet weights over past observations
        and computing a convex combination.

        Parameters
        ----------
        rewards : list[float]
            Historical rewards of an arm.

        Returns
        -------
        float
            Randomized estimate of the arm's mean.
        """
        w = np.random.dirichlet(np.ones(len(rewards)))
        return np.dot(w, rewards)

    def update(self, arm, reward):
        """
        Update internal statistics after observing a reward.

        Parameters
        ----------
        arm : int
            Index of selected arm.
        reward : float
            Observed reward.
        """
        self.cumRewards[arm] += reward
        self.nbDraws[arm] += 1

        self.meanRewards[arm] = self.cumRewards[arm] / self.nbDraws[arm]
        self.rewardHistory[arm].append(reward)