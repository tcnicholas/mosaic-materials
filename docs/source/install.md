# Install

```bash
pip install materials-mosaic
```

```{warning}
These are example recipes. Adjust for your environment.
```


::::{grid} 1 1 2 3
:gutter: 2

:::{grid-item}

```{dropdown} macOS
:class-container: sd-card sd-shadow-sm sd-rounded-2
:color: primary

**Install via Conda (recommended)**
```bash
mamba create -n lmp -c conda-forge lammps
mamba activate lmp
lmp -h
```
:::

:::{grid-item}

```{dropdown} Ubuntu / Debian
:class-container: sd-card sd-shadow-sm sd-rounded-2
:color: success

```bash
sudo apt update
sudo apt install lammps
lmp -h
```
:::

:::{grid-item}

```{dropdown} Windows (WSL or Conda)
:class-container: sd-card sd-shadow-sm sd-rounded-2
:color: info

```bash
mamba create -n lmp -c conda-forge lammps
mamba activate lmp
lmp -h
```
:::

::::
