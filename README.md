# Advanced Kerr Black Hole Simulation

**Developer: Shashank Daksh**

---

## Overview
This project is the world's most advanced **Kerr Black Hole Simulation** implemented in C++. It performs full general relativistic ray tracing in the Kerr metric, simulating photon trajectories and relativistic accretion disk radiation to generate a high dynamic range (HDR) image of a spinning black hole.

## Features
- **Metric:** Kerr (spinning black hole) in Boyer-Lindquist coordinates.
- **Integrator:** Adaptive Runge-Kutta-Fehlberg (RK45) with error control.
- **Physics:** Full general relativity, no Newtonian approximations.
- **Radiative Transfer:** Relativistic bolometric transport with frequency shifting.
- **Rendering:** High-resolution HDR image in PPM format.
- **Parallelization:** OpenMP support for multi-core acceleration.

## System Requirements
- C++ compiler with **C++11+** support.
- **OpenMP** enabled compiler (`g++` recommended).
- At least 8 GB RAM for high-resolution rendering.

## Compilation
```bash
g++ -O3 -fopenmp -ffast-math advanced_kerr.cpp -o kerr_sim
```

## Running the Simulation
```bash
./kerr_sim
```
The output will be a **PPM image file** named `blackhole_kerr.ppm`.

## Notes
- The simulation is computationally heavy at 4K resolution; consider reducing `WIDTH` and `HEIGHT` for testing.
- OpenMP will automatically parallelize the ray-tracing loop for faster rendering on multi-core systems.
- The code is modular and can be extended for different black hole parameters, disk models, or camera configurations.

## Developer
**Shashank Daksh** – Implemented the complete physics engine, integrator, and rendering pipeline.

---

Enjoy exploring the fascinating world of spinning black holes!
