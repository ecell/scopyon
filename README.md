scopyon
=======

[![PyPI version](https://badge.fury.io/py/scopyon.svg)](https://badge.fury.io/py/scopyon)
[![Readthedocs](https://readthedocs.org/projects/scopyon/badge/)](http://scopyon.readthedocs.io/)
[![unittest](https://github.com/ecell/scopyon/actions/workflows/unittest.yml/badge.svg)](https://github.com/ecell/scopyon/actions/workflows/unittest.yml)
[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/ecell/scopyon/master)

:microscope: Monte Carlo simulation toolkit for bioimaging systems

Documentation
--------------

See [https://scopyon.readthedocs.io/](https://scopyon.readthedocs.io/) for details.

Requirements
------------

Scopyon requires Python 3.13 or later. Its dependencies are Pillow 13 or
later, `hmmlearn`, `matplotlib`, `numpy`, `pint`, `pyyaml` and `scipy`.
Install `scikit-image` for spot detection and `plotly` for interactive plots.

Installation
------------

```shell-session
$ pip install scopyon
```

With `uv`:

```shell-session
$ uv pip install scopyon
```

Or install from source:

```shell-session
$ python setup.py test install
```

Quick start
-----------

```shell-session
$ python examples/twocolor.py
```

![TIRF Image](https://github.com/ecell/scopyon/raw/master/examples/twocolor_000.png)

License
-------

`scopyon` is licensed under the terms of BSD-3-Clause (see [LICENSE](/LICENSE)).

Citation
--------

If this package contributes to your work, please cite the followings.

[https://doi.org/10.1371/journal.pone.0130089](https://doi.org/10.1371/journal.pone.0130089)
