#!/bin/bash

# Set default parameters
default_grid_size_polar=1
default_grid_size_azimuth=1
default_run_distributed=false

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -h|--help)

            bold=$(tput bold)
            normal=$(tput sgr0)

            echo "Runs the torch-harmonics test suite."
            echo "${bold}Arguments:${normal}"
            echo "  ${bold}-h   | --help:${normal} Prints this text."
            echo "  ${bold}-d   | --run_distributed:${normal} Run the distributed test suite."
            echo "  ${bold}-p   | --grid_size_polar:${normal} Number of polar ranks for the distributed case (also -lat, --grid_size_lat)."
            echo "  ${bold}-a   | --grid_size_azimuth:${normal} Number of azimuth ranks for the distributed case (also -lon, --grid_size_lon)."

            shift
            exit 0
            ;;
        -p|--grid_size_polar|-lat|--grid_size_lat)
            grid_size_polar="$2"
            shift 2
            ;;
        -a|--grid_size_azimuth|-lon|--grid_size_lon)
            grid_size_azimuth="$2"
            shift 2
            ;;
        -d|--run_distributed)
            run_distributed=true
            shift
            ;;
        *)
            echo "Unknown argument: $1"
            exit 1
            ;;
    esac
done

# Use default values if arguments were not provided
grid_size_polar=${grid_size_polar:-$default_grid_size_polar}
grid_size_azimuth=${grid_size_azimuth:-$default_grid_size_azimuth}
run_distributed=${run_distributed:-$default_run_distributed}

echo "Running sequential tests:"
python3 -m pytest tests/test_convolution.py tests/test_legendre.py tests/test_sht.py tests/test_latitude_folding.py

# Run distributed tests if requested
if [ "$run_distributed" = "true" ]; then

    echo "Running distributed tests with the following parameters:"
    echo "Polar ranks: $grid_size_polar"
    echo "Azimuth ranks: $grid_size_azimuth"

    ngpu=$(( ${grid_size_polar} * ${grid_size_azimuth} ))

    mpirun --allow-run-as-root -np ${ngpu} bash -c "
        export CUDA_LAUNCH_BLOCKING=1;
        export WORLD_RANK=\${OMPI_COMM_WORLD_RANK};
        export WORLD_SIZE=\${OMPI_COMM_WORLD_SIZE};
        export RANK=\${OMPI_COMM_WORLD_RANK};
        export MASTER_ADDR=localhost;
        export MASTER_PORT=29501;
        export GRID_POLAR=${grid_size_polar};
        export GRID_AZIMUTH=${grid_size_azimuth};
        python3 -m pytest tests/test_distributed_sht.py
        python3 -m pytest tests/test_distributed_convolution.py
        python3 -m pytest tests/test_distributed_resample.py
        "
else
    echo "Skipping distributed tests."
fi
