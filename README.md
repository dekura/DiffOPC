# Differentiable OPC RL

The developing framework is beased on pytorch + [hydra configuring](https://hydra.cc/) template. [FRAMEWORK README](./docs/FRAMEWORK-README.md)

## 🚀  Quickstart

```bash
# clone project
git clone https://github.com/dekura/DiffOPC.git
cd DiffOPC

# [OPTIONAL] create conda environment
conda create -n dopc python=3.10
conda activate dopc

# install pytorch according to instructions
# https://pytorch.org/get-started/

# install requirements
pip install -r requirements.txt
```

## Run levelset

```bash
python src/opc/levelset.py
```

## Run segments


## EPE measurement setup

1. center_epe : choose the point based on the center of segmentation
2. iccad13_epe: choose the point based on iccad 13 contest.
3. epe_points: the real points used at the checking.

## Difference between RL env

### src/rl/dppo.py

```python
        metadata['epe_points'] = metadata['center_epe_points'].clone().detach()
        metadata['epe_types'] = metadata['center_epe_types']
        self.measure_indices = torch.where(vertices_fixed_list)[0].cpu()
        self.num_measure_points = self.measure_indices.shape[0]
```

1. Using the center points for RL variables. (Not the iccad13)
2. Only move the corner part EPE measurement points.



### src/rl/epe_ppo.py

```python
        # set up the measure points
        metadata['epe_points'] = metadata['iccad13_epes'].clone().detach()
        metadata['epe_types'] = metadata['iccad13_epe_types']
        self.measure_points = metadata['epe_points'].clone().detach().cpu()
        self.measure_points_types = metadata['epe_types']
        self.num_measure_points = self.measure_points.shape[0]
```


1. Using the iccad epe points as the RL movable variables.
2. Moving all measure points.