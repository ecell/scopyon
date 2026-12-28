#######################################
Welcome to scopyon's documentation!
#######################################

:code:`scopyon` is a Monte Carlo simulation toolkit for bioimagins systems.

The source code is available at `https://github.com/ecell/scopyon <https://github.com/ecell/scopyon>`_.

**************
Prerequisites
**************

Scopyon requires Python 3.13 or later. Its dependencies are Pillow 13 or
later, :code:`hmmlearn`, :code:`matplotlib`, :code:`numpy`, :code:`pint`,
:code:`pyyaml` and :code:`scipy`. Install :code:`scikit-image` for spot
detection and :code:`plotly` for interactive plots.

**************
Installation
**************

.. image:: https://badge.fury.io/py/scopyon.svg
    :target: https://badge.fury.io/py/scopyon

::

    pip install scopyon

or

::

    git clone https://github.com/ecell/scopyon.git
    cd scopyon
    python setup.py test install

**************
Quick start
**************

::

    python examples/twocolor.py

.. image:: https://github.com/ecell/scopyon/raw/master/examples/twocolor_000.png
    :alt: TIRF Image

*************
Examples
*************

See :doc:`examples/index` for a list of examples.

**********
License
**********

:code:`scopyon` is licensed under the terms of BSD-3-Clause (see `LICENSE <https://github.com/ecell/scopyon/blob/master/README.md>`_).

***********
Citation
***********

If this package contributes to your work, please cite the following.

`https://doi.org/10.1371/journal.pone.0130089 <https://doi.org/10.1371/journal.pone.0130089>`_

********
API
********

- :doc:`api/index`
- :doc:`api/scopyon`
