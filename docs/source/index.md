---
myst:
  html_meta:
    "description lang=en": |
      Top-level documentation for mosaic-materials docs, with links to the rest
      of the site...
html_theme.sidebar_secondary.remove: true
---

# MOSAIC-materials

**M**onte-Carlo **o**ptimisation with **s**cattering **a**nd **i**nteratomic-potential **c**onstraints for materials.

```{warning}
MOSAIC-materials currently requires an older version of LAMMPS (e.g., version 21 
Nov 2023) for radial distribution function computations due to a change in 
normalisation scheme. This will be updated in due course.
```

## Quick start

```{toctree}
:maxdepth: 2

Install <install>
```

## API

```{toctree}
:maxdepth: 3


API <_autoapi/mosaic_materials/index>
```

## Dependencies

```{seealso}
MOSAIC-materials uses [LAMMPS](https://github.com/lammps/lammps) as an engine 
for all interatomic potential, neighbour-list, and radial distribution function 
calculations.

To ensure this is scalable to large system sizes, we use MPI parallelisation
orchestrated through the [pylammpsmpi](https://github.com/pyiron/pylammpsmpi) 
package.
```
