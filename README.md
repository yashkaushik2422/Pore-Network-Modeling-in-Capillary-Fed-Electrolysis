## Project Aim & Background
This project was developed to comprehensively analyze the porous structures of water electrolyzers, with a specific focus on capillary-fed electrolysis. Understanding the intricate balance of water transport, capillary action, and gas evolution in these systems is critical for performance optimization. 

By leveraging advanced Python libraries like **OpenPNM** and **PoreSpy**, this toolkit provides a complete pipeline from raw image processing to reactive transport modeling. It enables the extraction of pore network architectures from CT scans and the simulation of complex multiphase transport phenomena. This includes modeling capillary rise, relative permeability, relative diffusivity, and Butler-Volmer kinetics within both mathematically generated Porous Transport Layers (PTLs) and real extracted membrane geometries.

# Porous Membrane Analysis Toolkit

This repository contains a fully Dockerized environment and a complete chronological Python pipeline for extracting, analyzing, and simulating transport through porous media, specifically tailored for Membranes and Porous Transport Layers (PTLs).

## Installation and Setup

To guarantee reproducibility across any device, this project runs inside a Docker container. Ensure Docker is installed on your machine. Open your terminal, navigate to this directory, and build the engine by running `sudo docker build -t pnm-project .`. This process uses the provided Dockerfile and environment.yml to compile all necessary high-performance libraries like PETSc and OpenMPI.

Once the build is complete, you can spin up the environment and mount your local files by running `sudo docker run -it -v $(pwd):/app pnm-project`.

## Pipeline Structure

The Python scripts are numbered chronologically. Scripts 01 and 02 handle raw TIF image analysis and pore network extraction using PoreSpy's SNOW2 algorithm. Scripts 03 through 08 perform multiphase physics simulations (Absolute Permeability, Tortuosity, Capillary Pressure, and Butler-Volmer kinetics) directly on the extracted membrane networks. 

Scripts 09 through 11 generate artificial networks representing porous components to calculate their respective properties with late-filling mechanics. Finally, scripts 12 through 14 cover advanced techniques like MEA stitching, transient imbibition and network stacking for scaling.
