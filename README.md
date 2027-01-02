# JSA-CoSet-Challenge

Code and results for *Sharing cloud verification work across replicated edge caches with coset challenges*.

## Folder Structure

| Folder | Runs On | Description |
|--------|---------|-------------|
| `cloud_server/` | Mini PC | Cloud server (coordinator & result storage) |
| `edge_server/` | Raspberry Pi | Edge server instances |
| `simulation/` | Any computer | Single-machine simulation |

Each device folder is standalone. Copy `cloud_server/` to your Mini PC and `edge_server/` to your Raspberry Pi.

## Physical Experiment

Both devices must be connected to the same local network (Ethernet is preferred over Wi-Fi).

### 1. Cloud Server (Mini PC)
Requires Python 3.9 or newer.

```bash
cd cloud_server
pip install -r requirements.txt      # first time only
python run_cloud.py
```

*Note: On Windows, allow Python on private networks if the firewall prompts you.*

### 2. Edge Server (Raspberry Pi)
Requires 64-bit Raspberry Pi OS.

```bash
cd edge_server
sudo apt install python3-numpy       # first time only
python3 run_edge.py --instances 4
```

The edge servers automatically discover and connect to the cloud server. If auto-discovery fails, pass the IP address shown on the cloud server console:

```bash
python3 run_edge.py --cloud <CLOUD_SERVER_IP>
```

### 3. Run the Experiment
On the Mini PC console, you will see the connected edge servers and the following prompt:

```text
  [y] start the full experiment   [t] quick test (3 rounds)   [l] list edge servers   [q] quit
Start the experiment? >
```

1. Type `t` and press Enter to run a quick test.
2. Type `y` and press Enter to start the full experiment.
3. To stop the edge servers after finishing, press `Ctrl+C` on the Raspberry Pi terminal.

### 4. Results
All results from the physical experiments are automatically stored on the cloud server inside:

```text
cloud_server/results/
```

## Simulation

To run the single-machine simulation:

```bash
cd simulation
pip install -r requirements.txt
python -m cosetedi selftest
python -m cosetedi run all --out results-intel
python -m cosetedi plots
```