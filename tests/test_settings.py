

from statrl.settings.bandits.stochastic.anytime._test import test as bsa_test
from statrl.settings.bandits.stochastic.knownhorizon._test import test as bskh_test
from statrl.settings.bandits.stochastic.batch._test import test as bsb_test
from statrl.settings.bandits.stochastic.bestarmidentification._test import test as bsbai_test
from statrl.settings.bandits.stochastic.kernel._test import test as bsk_test

from statrl.settings.bandits.adversarial.lipschitz._test import test as bal_test

from statrl.settings.markovdecisionprocess.discrete_nostructure._test import test as mdpd_test
from statrl.settings.markovdecisionprocess.gridworld._test import test as mdpgw_test

def test_anytime():
    bsa_test()

def test_knownhorizon():
    bskh_test()

def test_batch():
    bsb_test()

def test_bestarmidentification():
    bsbai_test()

def test_kernel():
    bsk_test()


def test_adversarial_lipschitz():
    bal_test()

def test_mdp_discrete():
    mdpd_test()

def test_mdp_gridworld():
    mdpgw_test()
