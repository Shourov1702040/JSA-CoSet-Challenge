# JSA-CoSet-Challenge

Code for *Sharing cloud verification work across replicated edge caches with coset challenges*.

## Setup

Copy the folders to their respective devices on the same local network:
* `cloud_server/` → Mini PC
* `edge_server/` → Raspberry Pi

## How to Run

### 1. Start the Cloud Server (Mini PC)
```bash
cd cloud_server
pip install -r requirements.txt
python run_cloud.py
```

### 2. Start the Edge Servers (Raspberry Pi)
```bash
cd edge_server
sudo apt install python3-numpy
python3 run_edge.py --instances 4
```
*(If it does not connect automatically, run: `python3 run_edge.py --cloud <CLOUD_SERVER_IP>`)*

### 3. Run the Experiment
On the Mini PC console:
1. Type `t` and press Enter for a quick test.
2. Type `y` and press Enter to start the full experiment.
3. Press `Ctrl+C` on the Raspberry Pi to stop the edge servers when done.

## Results
All results are stored on the cloud server in `cloud_server/results/`.