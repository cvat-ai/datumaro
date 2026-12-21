---
title: 'Installation'
linkTitle: 'Installation'
description: ''
weight: 1
---

### Dependencies

- Python (3.11+)
- [Git](https://git-scm.com/downloads) to fetch the source
- A C++ compiler and [Rust with Cargo](https://rustup.rs/) to build the native extensions

### Installation steps

Optionally, set up a virtual environment:

``` bash
python -m pip install virtualenv
python -m virtualenv venv
. venv/bin/activate
```

Install CVAT's fork of Datumaro with the default CLI dependencies.
Use the repository URL because the `datumaro` package on PyPI comes from
a different repository and may have different dependencies.

``` bash
python -m pip install "datumaro[default] @ git+https://github.com/cvat-ai/datumaro.git"
```

Read more about choosing between `datumaro` and `datumaro[default]`
[here](#core-install).

<a id="installation-plugins"></a>
#### Plugins

Datumaro has many plugins, which are responsible for dataset formats,
model launchers and other optional components. If a plugin has dependencies,
they can require additional installation. You can find the list of all the
plugin dependencies in the [plugins](/docs/user-manual/extending) section.

#### Customizing installation

<a id="core-install"></a>
For the core library alone, omit the `default` extra. The extra installs
dependencies for project management and dataset versioning.

``` bash
python -m pip install "datumaro @ git+https://github.com/cvat-ai/datumaro.git"
```

On servers and in containers without graphical libraries, set
`DATUMARO_HEADLESS=1` before installing to use `opencv-python-headless`
instead of `opencv-python`. For example, in Bash:

```bash
DATUMARO_HEADLESS=1 python -m pip install "datumaro @ git+https://github.com/cvat-ai/datumaro.git"
```

To test a specific branch or commit, append `@<branch-or-commit>` to the
Git URL inside the quotes. Use `--force-reinstall` if the same package
version is already installed.
